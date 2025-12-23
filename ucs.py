import math # untuk math.inf, math.isinf
import heapq # untuk priority queue
import re # untuk normalisasi string
from dataclasses import dataclass # untuk definisi data class
from typing import Any, Callable, Dict, Iterable, List, Optional, Tuple # untuk type hints
import pandas as pd # untuk membaca file Excel


# ============================================================
# 1) DATA STRUCTURE: Node
# ============================================================

# node untuk search tree
@dataclass
class Node:
    #  atribut node untuk search tree
    state: str # nama state (misal: Kota Medan)
    parent: Optional["Node"] = None # parent node (misal: Stabat)
    action: Optional[Any] = None # action yang diambil dari parent ke node ini
    path_cost: float = 0.0 # total cost dari root ke node ini

    #  method to retrieve solution path
    def solution_path(self) -> List[str]:
        """Balikkan path dari INITIAL ke node ini."""
        path = [] # list untuk menyimpan path
        cur: Optional[Node] = self # mulai dari node ini
        while cur is not None: # selama masih ada node
            path.append(cur.state) # tambahkan state ke path
            cur = cur.parent # pindah ke parent
        return list(reversed(path)) # balikkan path agar dari root ke node ini


# ============================================================
# 2) PROBLEM: Graph Route-Finding (actions = tetangga)
# ============================================================
# Representasi graph sebagai adjacency dict: graph[u][v] = weight
class GraphProblem:
    # inisialisasi problem dengan initial, goal, dan graph
    def __init__(self, initial: str, goal: str, graph: Dict[str, Dict[str, float]]):
        self.INITIAL = initial # nama state awal (misal: Stabat)
        self.GOAL = goal # nama state goal (misal: Padang Sidempuan)
        self.graph = graph  # adjacency dict: graph[u][v] = weight

    # apakah state adalah goal?
    def IS_GOAL(self, state: str) -> bool:
        # apakah state adalah goal?
        return state == self.GOAL
   
    # aksi-aksi yang dapat diambil dari state
    def ACTIONS(self, state: str) -> Iterable[str]: # Medan -> Stabat, Kabanjahe, Tebing tinggi
        # action = pilih tetangga tujuan (v)
        return self.graph.get(state, {}).keys()

    # hasil dari mengambil action dari state
    # Medan, kunjungi Kabanjahe -> Kabanjahe
    def RESULT(self, state: str, action: str) -> str:
        # hasil dari action "pergi ke v" adalah state v
        return action

    # cost dari mengambil action dari state ke result_state
    # Medan, kunjungi kabanjahe, kabanjahe -> jarak tempuh dari medan ke kabanjahe
    def ACTION_COST(self, state: str, action: str, result_state: str) -> float:
        # cost dari action "pergi ke v" adalah bobot edge (u,v)
        return self.graph[state][result_state]


# ============================================================
# 3) EXPAND(problem, node)
# ============================================================
# Menghasilkan node-node anak dari node yang diberikan 
# (ex: Medan -> tetangga-tetangganya (Kabanjahe, Stabat, Tebing Tinggi, ...)
def EXPAND(problem: GraphProblem, node: Node) -> Iterable[Node]:
    """
    function EXPAND(problem, node) yields nodes
        s <- node.STATE
        for each action in problem.ACTIONS(s) do
            s' <- problem.RESULT(s, action)
            cost <- node.PATH-COST + problem.ACTION-COST(s, action, s')
            yield NODE(STATE=s', PARENT=node, ACTION=action, PATH-COST=cost)
    """
    s = node.state #state node saat ini
    for action in problem.ACTIONS(s): #iterasi node tetangga
        s_prime = problem.RESULT(s, action) #node tetangga
        cost = node.path_cost + problem.ACTION_COST(s, action, s_prime) #cost total sampai node tetangga
        yield Node(state=s_prime, parent=node, action=action, path_cost=cost) #yield node tetangga baru


# ============================================================
# 4) Priority Queue helper (frontier ordered by f)
# ============================================================
# Implementasi priority queue dengan heapq, dengan tiebreaker
class PriorityQueue:
    # inisialisasi dengan fungsi key untuk ordering
    def __init__(self, key: Callable[[Node], float]):
        self.key = key
        self.heap: List[Tuple[float, int, Node]] = []
        self._tiebreak = 0

    # tambah node ke priority queue
    def add(self, node: Node) -> None:
        self._tiebreak += 1 # untuk menghindari masalah tiebreak
        heapq.heappush(self.heap, (self.key(node), self._tiebreak, node)) # push ke heap

    # pop node dengan f terkecil dari priority queue
    def pop(self) -> Node:
        # pop dari heap
        return heapq.heappop(self.heap)[2]

    # cek apakah priority queue kosong
    def is_empty(self) -> bool:
        # cek heap kosong
        return len(self.heap) == 0

    # untuk debugging: tampilkan semua item dalam priority queue
    def peek_all(self) -> List[Tuple[int, str, int]]:
        """
        Untuk debugging/print saja (tidak mempengaruhi algoritma).
        Return list berisi: (cost, state, tiebreak) dalam urutan naik.
        """
        items = [(int(cost), item.state, tie) for (cost, tie, item) in self.heap] # extract
        items.sort(key=lambda x: (x[0], x[2])) # sort ulang berdasarkan cost, tiebreak
        return items # return list


# ============================================================
# 5) BEST-FIRST-SEARCH(problem, f)  — MIRROR pseudocode AIMA
#    (ditambah print log)
# ============================================================

# algoritma best-first search umum
# input: problem, fungsi evaluasi f(node)
# output: node goal atau None jika gagal
def BEST_FIRST_SEARCH(
    problem: GraphProblem,
    f: Callable[[Node], float],
    verbose: bool = True
) -> Optional[Node]:
    """
    function BEST-FIRST-SEARCH(problem, f) returns a solution node or failure
        node <- NODE(STATE=problem.INITIAL)
        frontier <- a priority queue ordered by f, with node as an element
        reached <- a lookup table, with one entry with key problem.INITIAL and value node
        while not IS-EMPTY(frontier) do
            node <- POP(frontier)
            if problem.IS-GOAL(node.STATE) then return node
            for each child in EXPAND(problem, node) do
                s <- child.STATE
                if s is not in reached or child.PATH-COST < reached[s].PATH-COST then
                    reached[s] <- child
                    add child to frontier
        return failure
    """
    # inisialisasi node awal 
    node = Node(state=problem.INITIAL, path_cost=0.0)

    # inisialisasi frontier
    frontier = PriorityQueue(key=f) # priority queue dengan f sebagai key
    frontier.add(node) # masukkan node awal ke frontier

    # inisialisasi reached
    reached: Dict[str, Node] = {problem.INITIAL: node} # reached[state] = node dengan cost terbaik ke state

    # debug print
    if verbose:
        print(f"[INIT] initial={problem.INITIAL}, goal={problem.GOAL}")
        print(f"       reached[{problem.INITIAL}]=0, others implicitly ∞")
        print(f"       frontier={frontier.peek_all()}\n")

    # main loop
    step = 0 # untuk penomoran step
    # ulangi selama frontier tidak kosong
    while not frontier.is_empty():
        # pop node dengan f terkecil dari frontier
        step += 1 # increment step
        node = frontier.pop() # pop dari frontier

        # debug print node yang di-pop
        if verbose:
            print(f"[STEP {step}] POP -> state='{node.state}', PATH-COST={int(node.path_cost)}")

        # cek apakah node adalah goal
        if problem.IS_GOAL(node.state):
            if verbose:
                print(f"[GOAL] Found goal '{node.state}' with total cost={int(node.path_cost)}\n")
            return node

        any_update = False
        # untuk setiap child dari EXPAND(problem, node)
        for child in EXPAND(problem, node):
            # ambil state, cost baru
            s = child.state
            
            # cost baru dari root ke child
            new_cost = child.path_cost

            # bandingkan dengan cost terbaik sebelumnya untuk state s
            old_cost = reached[s].path_cost if s in reached else math.inf

            # jika s belum pernah dicapai, atau cost baru lebih baik
            if (s not in reached) or (new_cost < old_cost):
                # simpan/update reached dan masukkan ke frontier
                reached[s] = child

                # masukkan child ke frontier
                frontier.add(child)
                
                # simpan bahwa ada update
                any_update = True

                # simpan bahwa ada update
                if verbose:
                    old_txt = "∞" if math.isinf(old_cost) else str(int(old_cost)) # untuk print
                    print(f"  UPDATE reached[{s}]: {old_txt} -> {int(new_cost)}  (push)") #
            else: # tidak ada update
                if verbose:
                    # old_cost pasti finite di sini karena s ada di reached
                    print(f"  SKIP   {s}: best={int(old_cost)} <= new={int(new_cost)}")

        # debug print frontier setelah expand
        if verbose:
            #  jika tidak ada update dari EXPAND
            if not any_update:
                print("  (No updates from EXPAND)")
            # tampilkan frontier ringkas
            print(f"  frontier={frontier.peek_all()}\n")

    # jika loop selesai tanpa menemukan goal
    if verbose:
        print("[FAILURE] frontier empty, goal not found.\n")

    return None  # failure


# ============================================================
# 6) UNIFORM-COST-SEARCH(problem)
# ============================================================

# algoritma uniform-cost search (best-first search dengan f = path-cost)
def UNIFORM_COST_SEARCH(problem: GraphProblem, verbose: bool = True) -> Optional[Node]:
    """
    function UNIFORM-COST-SEARCH(problem) returns a solution node, or failure
        return BEST-FIRST-SEARCH(problem, PATH-COST)
    """
    # panggil BEST-FIRST-SEARCH dengan f = path-cost
    # Hasilnya adalah node goal atau None jika tidak ditemukan
    return BEST_FIRST_SEARCH(problem, f=lambda n: n.path_cost, verbose=verbose)


# ============================================================
# 7) Load adjacency matrix Excel -> adjacency dict graph[u][v] = w
# ============================================================
# Membaca file Excel yang berisi adjacency matrix, lalu mengubahnya menjadi adjacency dict
def load_graph_from_adjacency_xlsx(
    xlsx_path: str,
    sheet_name: Optional[str] = None,
    round_to_int: bool = True
) -> Dict[str, Dict[str, float]]:
    def norm(s: str) -> str:
        s = str(s).strip()
        s = re.sub(r"\s+", " ", s)
        return s

    xl = pd.ExcelFile(xlsx_path)
    sheet = sheet_name or xl.sheet_names[0]
    mat = pd.read_excel(xlsx_path, sheet_name=sheet, index_col=0)

    mat.index = [norm(i) for i in mat.index]
    mat.columns = [norm(c) for c in mat.columns]

    # handle koma desimal -> titik, lalu numeric
    mat_num = mat.applymap(lambda x: str(x).replace(",", ".") if pd.notna(x) else x)
    mat_num = mat_num.apply(pd.to_numeric, errors="coerce").fillna(0.0)

    if round_to_int:
        mat_num = mat_num.applymap(lambda x: int(round(float(x))) if float(x) > 0 else 0)

    graph: Dict[str, Dict[str, float]] = {}
    for u in mat_num.index:
        for v in mat_num.columns:
            w = float(mat_num.loc[u, v])
            if w > 0:
                graph.setdefault(u, {})[v] = w

    return graph


# ============================================================
# 8) CONTOH RUN (Stabat -> Padang Sidempuan)
# ============================================================
# Contoh penggunaan UCS pada graph dari adjacency matrix Excel
if __name__ == "__main__":
    # load graph dari file Excel
    XLSX = "adjacency_matrix_sumut_osm.xlsx"

    # muat graph dari adjacency matrix Excel
    graph = load_graph_from_adjacency_xlsx(XLSX, round_to_int=True)

    # definisikan problem rute dari Stabat ke Padang Sidempuan
    problem = GraphProblem(initial="Stabat", goal="Padang Sidempuan", graph=graph)

    # jalankan uniform-cost search
    # Hasilnya adalah node goal atau None jika tidak ditemukan
    result = UNIFORM_COST_SEARCH(problem, verbose=True)

    #  tampilkan hasil
    if result is None: # tidak ditemukan
        print("FAILURE: goal tidak ditemukan.")
    else: # ditemukan
        route = result.solution_path()
        print("=== RESULT ===")
        print("Route :", " -> ".join(route))
        print("Cost  :", int(result.path_cost), "km")
