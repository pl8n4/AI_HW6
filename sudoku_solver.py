import time
from typing import Dict, List, Optional, Set, Tuple

GridCoord = Tuple[int, int]
Domain = Dict[GridCoord, Set[int]]
Assignment = Dict[GridCoord, int]

GRID_SIZE = 9
BOX_SIZE = 3
DIGITS = tuple(range(1, 10))
TIME_LIMIT_SECONDS = 3600.0
VARIABLES = [(row, col) for row in range(GRID_SIZE) for col in range(GRID_SIZE)]


def build_peers() -> Dict[GridCoord, Set[GridCoord]]:
    """
        Pre-compute the coordinates that share a row, column, or box with each
        cell so that constraint checks are quick during search. Returns 
        dictionary mapping each coordinate to its set of peers.
    """

    peers: Dict[GridCoord, Set[GridCoord]] = {}
    for row, col in VARIABLES:
        neighbor_cells: Set[GridCoord] = set()
        # Same row neighbors.
        for other_col in range(GRID_SIZE):
            if other_col != col:
                neighbor_cells.add((row, other_col))
        # Same column neighbors.
        for other_row in range(GRID_SIZE):
            if other_row != row:
                neighbor_cells.add((other_row, col))
        # Same 3x3 box neighbors.
        box_start_row = (row // BOX_SIZE) * BOX_SIZE
        box_start_col = (col // BOX_SIZE) * BOX_SIZE
        for r in range(box_start_row, box_start_row + BOX_SIZE):
            for c in range(box_start_col, box_start_col + BOX_SIZE):
                if (r, c) != (row, col):
                    neighbor_cells.add((r, c))
        peers[(row, col)] = neighbor_cells
    return peers


def initialize_domains(
row_strings: List[str], peers: Dict[GridCoord, Set[GridCoord]]
) -> Tuple[Domain, Assignment]:
    """
        Takes the pre-computed peer map for the grid and converts the textual 
        puzzle description into domains, then propagate the fixed clues to 
        shrink neighbor domains before search even begins.
    """

    if len(row_strings) != GRID_SIZE:
        raise ValueError("Each puzzle must provide exactly 9 rows.")

    domains: Domain = {(row, col): set(DIGITS) for row, col in VARIABLES}
    assignment: Assignment = {}

    for row, row_string in enumerate(row_strings):
        if len(row_string) != GRID_SIZE:
            raise ValueError(f"Row {row + 1} must contain 9 characters.")
        for col, char in enumerate(row_string):
            if char not in "0123456789":
                raise ValueError("Rows may only contain digits 0-9.")
            if char == "0":
                continue
            value = int(char)
            domains[(row, col)] = {value}
            assignment[(row, col)] = value

    for coord, value in list(assignment.items()):
        enforce_clue(coord, value, domains, assignment, peers)

    return domains, assignment


def enforce_clue(
    coord: GridCoord,
    value: int,
    domains: Domain,
    assignment: Assignment,
    peers: Dict[GridCoord, Set[GridCoord]],
) -> None:
    """
        Propagate a fixed clue by removing its value from neighbor domains to 
        ensure that the givens already satisfy Sudoku constraints before the
        backtracking search begins.
    """

    for neighbor in peers[coord]:
        if neighbor in assignment:
            if assignment[neighbor] == value:
                raise ValueError("Puzzle has conflicting givens.")
            continue
        if value in domains[neighbor]:
            domains[neighbor].remove(value)
            if not domains[neighbor]:
                raise ValueError("A domain emptied while processing givens.")


def select_unassigned_variable(
    domains: Domain,
    assignment: Assignment,
    peers: Dict[GridCoord, Set[GridCoord]],
) -> Tuple[Optional[GridCoord], int, int]:
    """
        Pick the next variable using MRV, degree, and deterministic ties.
    """

    best_coord: Optional[GridCoord] = None
    best_key: Optional[Tuple[int, int, int, int]] = None
    best_domain = 0
    best_degree = 0

    for coord in VARIABLES:
        if coord in assignment:
            continue
        domain_size = len(domains[coord])
        degree = sum(1 for neighbor in peers[coord] if neighbor not in assignment)
        comparison_key = (domain_size, -degree, coord[1], coord[0])
        if best_key is None or comparison_key < best_key:
            best_coord = coord
            best_key = comparison_key
            best_domain = domain_size
            best_degree = degree

    return best_coord, best_domain, best_degree


def order_domain_values(coord: GridCoord, domains: Domain) -> List[int]:
    """
        Return the available values for the coordinate in ascending order.
    """

    return sorted(domains[coord])


def forward_check(
    coord: GridCoord,
    value: int,
    domains: Domain,
    assignment: Assignment,
    peers: Dict[GridCoord, Set[GridCoord]],
) -> Tuple[bool, List[Tuple[GridCoord, int]]]:
    """
        Run forward checking after assigning a value.
        Remove the chosen value from neighbor domains and detect dead-ends
        early to prune the search tree.
    """

    pruned: List[Tuple[GridCoord, int]] = []
    for neighbor in peers[coord]:
        if neighbor in assignment:
            continue
        neighbor_domain = domains[neighbor]
        if value in neighbor_domain:
            neighbor_domain.remove(value)
            pruned.append((neighbor, value))
            if not neighbor_domain:
                return False, pruned
    return True, pruned


def restore_pruned(pruned: List[Tuple[GridCoord, int]], domains: Domain) -> None:
    """Undo forward-checking removals during backtracking."""

    for coord, value in pruned:
        domains[coord].add(value)


def backtracking_search(
    domains: Domain,
    assignment: Assignment,
    peers: Dict[GridCoord, Set[GridCoord]],
    start_time: float,
    time_limit: float,
    decision_log: List[Tuple[GridCoord, int, int, int]],
) -> Tuple[Optional[Assignment], bool]:
    """
        Recursive backtracking search with all required heuristics.
        Explore assignments depth-first while applying MRV, degree
        tie-breaking, ordering constraints, forward checking, and the
        time-out guard.
    """

    if len(assignment) == GRID_SIZE * GRID_SIZE:
        return dict(assignment), False

    if time.process_time() - start_time > time_limit:
        return None, True

    coord, domain_size, degree = select_unassigned_variable(domains, assignment, peers)
    if coord is None:
        return None, False

    original_domain = domains[coord].copy()
    for value in order_domain_values(coord, domains):
        assignment[coord] = value
        domains[coord] = {value}
        if len(decision_log) < 4:
            decision_log.append((coord, domain_size, degree, value))

        consistent, pruned = forward_check(coord, value, domains, assignment, peers)
        if consistent:
            result, timed_out = backtracking_search(
                domains, assignment, peers, start_time, time_limit, decision_log
            )
            if result is not None:
                return result, False
            if timed_out:
                restore_pruned(pruned, domains)
                del assignment[coord]
                domains[coord] = original_domain.copy()
                return None, True

        restore_pruned(pruned, domains)
        del assignment[coord]
        domains[coord] = original_domain.copy()

        if time.process_time() - start_time > time_limit:
            return None, True

    return None, False


def format_variable(coord: GridCoord) -> str:
    """Convert a coordinate into the user-friendly R#C# label"""

    row, col = coord
    return f"R{row + 1}C{col + 1}"


def format_grid(assignment: Assignment) -> List[str]:
    """Return the solved grid as a list of row strings"""

    rows: List[str] = []
    for row in range(GRID_SIZE):
        row_digits = [str(assignment[(row, col)]) for col in range(GRID_SIZE)]
        rows.append("".join(row_digits))
    return rows


def solve_puzzle(label: str, rows: List[str], peers: Dict[GridCoord, Set[GridCoord]]) -> None:
    """Solve one puzzle instance and print the requested outputs"""

    print(f"Puzzle {label.upper()}")
    try:
        domains, givens = initialize_domains(rows, peers)
    except ValueError as exc:
        print(f"  Puzzle rejected: {exc}")
        print()
        return

    decision_log: List[Tuple[GridCoord, int, int, int]] = []
    assignment = dict(givens)
    start_time = time.process_time()
    solution, timed_out = backtracking_search(
        domains, assignment, peers, start_time, TIME_LIMIT_SECONDS, decision_log
    )
    elapsed = time.process_time() - start_time

    if decision_log:
        print("  First four assignments:")
        for idx, (coord, domain_size, degree, value) in enumerate(decision_log, 1):
            print(
                f"    {idx}. {format_variable(coord)} | domain={domain_size} | "
                f"degree={degree} | value={value}"
            )
    else:
        print("  First four assignments: No search assignments were required.")

    if timed_out:
        print("  Result: Search terminated after exceeding the 1-hour CPU limit.")
        print(f"  CPU time: {elapsed:.4f} seconds")
    elif solution is None:
        print("  Result: No solution found within the allotted time.")
        print(f"  CPU time: {elapsed:.4f} seconds")
    else:
        print("  Solution:")
        for row in format_grid(solution):
            print(f"    {row}")
        print(f"  CPU time: {elapsed:.4f} seconds")

    print()


PUZZLES: Dict[str, List[str]] = {
    "a": [
        "001002000",
        "005006030",
        "460005000",
        "000104000",
        "600800143",
        "000090508",
        "800049050",
        "100320000",
        "009000300",
    ],
    "b": [
        "005010000",
        "002004030",
        "109000206",
        "200030000",
        "040000700",
        "500007001",
        "000603000",
        "060100000",
        "000070050",
    ],
    "c": [
        "670000000",
        "025000000",
        "090560200",
        "300080900",
        "000000801",
        "000470000",
        "008600090",
        "000000010",
        "106050070",
    ],
}


def main() -> None:
    """Entry point: build peers and solve each puzzle sequentially"""

    peers = build_peers()
    for label, rows in PUZZLES.items():
        solve_puzzle(label, rows, peers)


if __name__ == "__main__":
    main()
