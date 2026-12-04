import re
import sys
import math
import time
import signal
import argparse
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from pyscipopt import Model, Sepa, SCIP_RESULT
import networkx as nx
from tqdm import tqdm
import math
import Convex_hull as IO
import Plotting as PLOT
import Precutting as PC
import Creating_LP as CLP
import Administration_and_loading as AL
import Seperator as SEP
INIT_DIR = Path(__file__).parent / "init_solutions"
import json
import os

# ## Running

def add_seperator(model, var_x : list, var_y : list, circles : list, root_hulls : list, mode : int, seperator : int, update : int, hull_of_facility : list = None) -> None:
    '''
    This function checks if the seperator has to be added or not
    '''
    if seperator == 0 and update == 0:
        return None
    sepa = SEP.HullSeperator(var_x, var_y, circles, root_hulls, seperator, update, hull_of_facility, mode)
    model.includeSepa(sepa, "hull_sepa", "Constraints of the convex hull of the feasible region", priority=1000, freq=1)
    return None

class TimeUp(Exception):
    '''
    This is raised in the Python code when the time limit of the whole run is over.
    '''
    pass


def time_is_up(signum, frame) -> None:
    raise TimeUp()


def set_alarm(deadline : float | None) -> None:
    '''
    Makes sure that TimeUp is raised in the Python code when the deadline is over, a deadline of None turns the alarm off.
    SCIP can not be interrupted in this way, so the alarm is turned off from the moment that SCIP starts and SCIP gets its own time limit.
    '''
    if not hasattr(signal, "SIGALRM"):
        return None
    if deadline is None:
        signal.setitimer(signal.ITIMER_REAL, 0)
    else:
        signal.setitimer(signal.ITIMER_REAL, max(deadline - time.perf_counter(), 1e-3))
    return None


def optimize_with_deadline(model, deadline : float) -> None:
    '''
    Solves the model with the time that is left until the deadline as time limit of SCIP.
    '''
    remaining = deadline - time.perf_counter()
    if remaining <= 0:
        raise TimeUp()
    model.setParam('limits/time', remaining)
    set_alarm(None)
    model.optimize()
    return None


def print_summary(OFP, instance : dict, total_time : float, settings : str, progress : dict) -> None:
    '''
    A short summary at the end, so that the result is easy to find in the text file.
    '''
    print("=" * 60)
    print("Summary")
    print(f"Facilities: {instance['facilities']}, communities: {len(instance['communities'])}, {settings}")
    print(f"Status: {OFP.getStatus()}, total time: {total_time:.2f} s")
    solution = AL.get_solution(OFP, instance)
    if solution is None:
        print("No solution was found.")
    else:
        facility_points, L = solution
        print(f"Objective L (squared distance): {L}")
        print(f"Radius sqrt(L): {np.sqrt(L)}")
        for i, f in enumerate(facility_points):
            print(f"Facility {i}: x = {f[0]}, y = {f[1]}")
    print_progress(progress)
    print("=" * 60, flush=True)
    return None


def print_progress(progress : dict) -> None:
    '''
    Prints how far the run has come, the lines are used by run_all.sh for the csv file.
    '''
    print(f"Nodes: {progress['nodes']}")
    if progress['total'] is not None:
        print(f"Subproblems: {progress['done']} of {progress['total']}")
    if progress['gap'] is not None:
        print(f"Gap: {progress['gap']}")
    return None

def get_init_sol(instance : dict) -> tuple[tuple, float, bool]:
    name = instance.get('name')
    file = INIT_DIR / f"{name}.json"
    if name is not None and file.exists():
        data = json.loads(file.read_text())
        if data['max_time'] == 5:
            return (data['r'], data['facilities']), data['time'], True
    x_lb, x_ub = instance['x_bounds']
    y_lb, y_ub = instance['y_bounds']
    begin = time.perf_counter()
    Init_sol = PC.create_init_sol(instance['facilities'], instance['communities'], x_lb, x_ub, y_lb, y_ub, instance['ff_sq_bounds'][0], 0)
    init_time = time.perf_counter() - begin
    if name is not None and Init_sol[1] != []:
        INIT_DIR.mkdir(exist_ok=True)
        tmp = INIT_DIR / f"{name}.{os.getpid()}.tmp" # Written under another name first, so that a run that reads the file never sees half of it
        tmp.write_text(json.dumps({'r': Init_sol[0], 'facilities': Init_sol[1], 'time': init_time, 'max_time': INIT_MAX_TIME}))
        os.replace(tmp, file)
    return Init_sol, init_time, False



def print_timeout(instance : dict, total_time : float, settings : str, progress : dict) -> None:
    '''
    The summary when the time limit of the whole run is over, it says how far the run has come.
    '''
    model = progress['model']
    if model is not None and 9 <= model.getStage() <= 11: # The model has been (partly) solved, so we can read it
        progress['nodes'] += model.getNNodes()
        progress['gap'] = model.getGap()
        solution = AL.get_solution(model, instance)
        if solution is not None and solution[1] > progress['best_L']:
            progress['best_L'] = solution[1]
    print("=" * 60)
    print("Summary")
    print(f"Facilities: {instance['facilities']}, communities: {len(instance['communities'])}, {settings}")
    print(f"Status: timelimit, total time: {total_time:.2f} s")
    print(f"The time limit was reached while: {progress['phase']}")
    if progress['best_L'] is None:
        print("No solution was found, not even the initial solution.")
    else:
        print(f"Objective L (squared distance): {progress['best_L']}")
        print(f"Radius sqrt(L): {np.sqrt(progress['best_L'])}")
    print_progress(progress)
    print("=" * 60, flush=True)
    return None


def run(instance : dict, mode: int, plot : bool = False, plot_file : str = None, presolve_limit : float = 1000, time_limit : float = 3600, precutting : int = 0, seperator : int = 0, update : int = 0, start : float = None) -> None:
    '''
    This functions runs our program
    :param instance: The instance that we want to solve, as given by read_instance.
    :param mode: This is either 0 or 1 and it denotes the methods to make the hull, 0 is LP, and 1 is GS.
    :param plot: This is a bool which turns on or off the plot of the solution.
    :param plot_file: If this is given the plot is saved to this file instead of shown.
    :param time_limit: The time limit in seconds for everything, so also for the initial solution and for making the hulls. When it is over we stop and say how far we have come.
    :param precutting: This is either 0 or 1, 0 is off and 1 is on.
    :param seperator: This is either 0 or 1, 0 is off and 1 is on. When it is on the hull only gets added as constraints that the LP solution violates.
    :param update: 0 does not update the hull during the process, 1 makes the hull again from scratch (LP or GS) with the new bounds, 2 cuts the hull of the last node (only GS).
    :param start: The time (time.perf_counter()) at which the program started, by default this is the moment that run is called.
    '''
    assert update in (0, 1) or mode == 1, "Updating from the last hull is only possible with GS (mode 1)."
    if start is None:
        start = time.perf_counter()
    deadline = start + time_limit
    settings = f"mode: {mode}, precutting: {precutting}, seperator: {seperator}, update: {update}"
    # How far we have come, this is used for the summary when the time is over
    progress = {'phase': 'making the initial solution', 'model': None, 'best_L': None, 'nodes': 0, 'gap': None, 'done': None, 'total': None}
    if hasattr(signal, "SIGALRM"):
        signal.signal(signal.SIGALRM, time_is_up)
    set_alarm(deadline)
    try:
        run_steps(instance, mode, plot, plot_file, precutting, seperator, update, start, deadline, settings, progress)
    except TimeUp:
        set_alarm(None)
        print_timeout(instance, time.perf_counter() - start, settings, progress)
    finally:
        set_alarm(None)
    return None


def run_steps(instance : dict, mode: int, plot : bool, plot_file : str, precutting : int, seperator : int, update : int, start : float, deadline : float, settings : str, progress : dict) -> None:
    '''
    This functions runs our program
    :param instance: The instance that we want to solve, as given by read_instance.
    :param mode: This is either 0 or 1 and it denotes the methods to make the hull, 0 is LP, and 1 is GS.
    :param plot: This is a bool which turns on or off the plot of the solution.
    :param plot_file: If this is given the plot is saved to this file instead of shown.
    :param precutting: This is either 0 or 1, 0 is off and 1 is on.
    :param seperator: This is either 0 or 1, 0 is off and 1 is on. When it is on the hull only gets added as constraints that the LP solution violates.
    :param update: 0 does not update the hull during the process, 1 makes the hull again from scratch (LP or GS) with the new bounds, 2 cuts the hull of the last node (only GS).
    '''
    assert update in (0, 1) or mode == 1, "Updating from the last hull is only possible with GS (mode 1)."
    facilities = instance['facilities']
    x_lb, x_ub = instance['x_bounds']
    y_lb, y_ub = instance['y_bounds']
    min_FF_dist = instance['ff_sq_bounds'][0]
    communities = instance['communities']
    Init_sol, init_time, from_file = get_init_sol(instance)
    if from_file:
        start -= init_time
        deadline -= init_time
        set_alarm(deadline)
    progress['best_L'] = Init_sol[0] ** 2
    progress['phase'] = 'making the hull'
    circles = []
    for i in communities:
        circles.append([i[0], i[1], Init_sol[0]])
    solutions = IO.generate_points(x_lb, x_ub, y_lb, y_ub)


    if precutting == 0:
        # This means that we only have one box that we have shrunken using the LP method or the GS method
        OFP = CLP.create_LP(x_lb, x_ub, y_lb, y_ub, communities, facilities, min_FF_dist, mode)
        if seperator == 0 and update == 0:
            OFP = CLP.update_LP(OFP, circles, x_lb, x_ub, y_lb, y_ub, mode, facilities)
        else:
            # The constraints of the hull are not in the model, the seperator adds them
            if mode == 0:
                root_hull = IO.feas_region_box_LP(x_lb, x_ub, y_lb, y_ub, circles, solutions)[1]
            else:
                root_hull = list(IO.feas_region_box_GS(x_lb, x_ub, y_lb, y_ub, circles))
            all_vars = OFP.getVars()
            add_seperator(OFP, all_vars[:facilities], all_vars[facilities:2 * facilities], circles, [root_hull], mode, seperator, update)
        progress['phase'] = 'solving with SCIP'
        progress['model'] = OFP
        optimize_with_deadline(OFP, deadline)
        progress['nodes'] = OFP.getNNodes()
        progress['gap'] = OFP.getGap()
        OFP.printStatistics()
        OFP.printBestSol()
        print_summary(OFP, instance, time.perf_counter() - start, settings, progress)
        if plot == True:
            PLOT.plot_solution(OFP, instance, plot_file)
        return None


    else: # Precutting == 1
        # We divide into the different sets
        if mode == 0:
            subsets_of_points, planes = IO.feas_region_box_LP_cutting(x_lb, x_ub, y_lb, y_ub, circles, solutions)
            root_hulls = planes
        else:
            subsets_of_points, not_used_points = IO.feas_region_box_GS_cutting(x_lb, x_ub, y_lb, y_ub, circles)
            root_hulls = [[subsets_of_points[h], not_used_points[h]] for h in range(len(subsets_of_points))]
        poss_places = len(subsets_of_points)
        progress['phase'] = 'making the combinations of the hulls'
        subproblems_combinations = PC.combinations(facilities, poss_places, subsets_of_points, min_FF_dist, x_lb, x_ub, y_lb, y_ub)
        best_found_sol = Init_sol[0] ** 2
        index_bfs = [-1]
        progress['total'], progress['done'] = len(subproblems_combinations), 0

        # We now want to create all of the subproblem
        print(f"We are going to be looking at {len(subproblems_combinations)} combinations. After the best possible solution will be pasted.")
        OFP = {}
        OFP_optimal = {}
        pbar = tqdm(range(len(subproblems_combinations)), desc="Subproblems")
        for i in pbar:
            progress['phase'] = f"solving subproblem {i + 1} of {len(subproblems_combinations)}"
            comb = subproblems_combinations[i]
            hull_of_facility = []
            OFP[i] = Model(f'OFP_{i} problem with {facilities} facilities (with minimal distance {min_FF_dist}) and {len(circles)} communities and combinations {comb}.')
            ObnFacilities_x = [OFP[i].addVar(vtype='C', lb=x_lb, ub=x_ub, name=f"x_{j}") for j in range(facilities)]
            ObnFacilities_y = [OFP[i].addVar(vtype='C', lb=y_lb, ub=y_ub, name=f"y_{j}") for j in range(facilities)]
            for l in range(facilities):
                var = [ObnFacilities_x[l], ObnFacilities_y[l]]
                # The minimal distance between the facilities has to be added to OFP, and a facility does not need a distance to itself
                for k in range(l + 1, facilities):
                    var2 = [ObnFacilities_x[k], ObnFacilities_y[k]]
                    OFP[i].addCons(((var[0] - var2[0]) ** 2 + (var[1] - var2[1]) ** 2) >= min_FF_dist, f'MinDistF{l}_F{k}')

                # Now comes the extra step, here we specifically make it so that the facilities are in a certain spot
                for m in range(poss_places):
                    if comb[m] != 0:
                        comb[m] -= 1
                        hull_of_facility.append(m)
                        if mode == 0:
                            CLP.add_conv_hull_cons_precut_LP(OFP[i], var[0], var[1], root_hulls[m])
                        else:
                            CLP.add_conv_hull_cons_precut_GS(OFP[i], var[0], var[1], subsets_of_points[m])
                        break

            # The hulls stay in the model, the seperator makes them smaller when the bounds of a node get smaller
            add_seperator(OFP[i], ObnFacilities_x, ObnFacilities_y, circles, root_hulls, mode, seperator, update, hull_of_facility)
            CLP.create_objective(OFP[i], ObnFacilities_x, ObnFacilities_y, circles, best_found_sol)
            OFP[i].hideOutput()
            progress['model'] = OFP[i]
            optimize_with_deadline(OFP[i], deadline)
            progress['nodes'] += OFP[i].getNNodes()
            if OFP[i].getStatus() != 'timelimit':
                progress['done'] = i + 1
            if OFP[i].getNSols() > 0:
                L = OFP[i].getObjVal()
                if L > best_found_sol:
                    best_found_sol = L
                    progress['best_L'] = L
                    index_bfs = [i]
                    for OFPI in OFP_optimal.values():
                        OFPI.freeProb()
                    OFP_optimal = {i : OFP[i]}
                elif abs(L - best_found_sol) < 1e-9:
                    index_bfs = index_bfs + [i]
                    OFP_optimal[i] = OFP[i]
                else:
                    OFP[i].freeProb()
            else:
                OFP[i].freeProb()

            del OFP[i]
            progress['model'] = None
            pbar.set_postfix(best_radius=f"{np.sqrt(best_found_sol):.4f}")

        for j in index_bfs:
            if j == -1:
                print(f"The best solution found was the initials solution: {Init_sol}, no subproblem found a better one.")
                continue
            OFP_optimal[j].printStatistics()
            OFP_optimal[j].printBestSol()

        if index_bfs[0] == -1:
            print("=" * 60)
            print("Summary")
            print(f"Facilities: {facilities}, communities: {len(communities)}, {settings}")
            print(f"Status: optimal, total time: {time.perf_counter() - start:.2f} s")
            print("No subproblem found a solution better than the initial solution.")
            print(f"Objective L (squared distance): {best_found_sol}")
            print(f"Radius sqrt(L): {np.sqrt(best_found_sol)}")
            print_progress(progress)
            print("=" * 60, flush=True)
            return None

        print_summary(OFP_optimal[index_bfs[0]], instance, time.perf_counter() - start, settings, progress)
        if plot == True:
            PLOT.plot_solution(OFP_optimal[index_bfs[0]], instance, plot_file)
        return None
            



def main() -> None:
    '''
    This reads the command line and runs the instance, it is used by run.sh.
    '''
    parser = argparse.ArgumentParser(description="Run an instance of the obnoxious facility location problem.")
    parser.add_argument("instance", help="The name of the instance, for example ofl_2_100i")
    parser.add_argument("--mode", type=int, default=1, choices=[0, 1], help="0 is LP, 1 is GS (default 1)")
    parser.add_argument("--precutting", type=int, default=0, choices=[0, 1], help="0 is off, 1 is on (default 0)")
    parser.add_argument("--seperator", "--separator", dest="seperator", type=int, default=0, choices=[0, 1], help="0 is off, 1 is on (default 0)")
    parser.add_argument("--update", type=int, default=0, choices=[0, 1, 2], help="0 does not update the hull, 1 makes it again from scratch, 2 cuts the hull of the last node, only with GS (default 0)")
    parser.add_argument("--plot-file", default=None, help="Saves the plot of the solution to this file")
    parser.add_argument("--time-limit", type=float, default=3600, help="The time limit in seconds for everything, also the initial solution and the hulls (default 3600)")
    start = time.perf_counter()
    args = parser.parse_args()

    # When the plot is saved to a file we do not need a window, so this also works without a screen
    if args.plot_file is not None:
        plt.switch_backend("Agg")

    path = AL.find_instance(args.instance)
    instance = AL.read_instance(str(path.relative_to(AL.INSTANCE_DIR)))
    print(f"Instance: {path.name}", flush=True)
    run(instance, args.mode, plot=args.plot_file is not None, plot_file=args.plot_file, presolve_limit=600, time_limit=args.time_limit, precutting=args.precutting, seperator=args.seperator, update=args.update, start=start)
    return None


if __name__ == "__main__":
    main()



