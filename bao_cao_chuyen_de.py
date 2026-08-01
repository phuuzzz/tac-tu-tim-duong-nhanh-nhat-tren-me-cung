import heapq
import random
import pyglet
from pyglet import shapes

# ==========================================
# 1. CẤU HÌNH KÍCH THƯỚC & MÀU SẮC
# ==========================================
ROWS = 25  # Nên để số lẻ để thuật toán tạo mê cung hoạt động tốt nhất
COLS = 35  
CELL_SIZE = 30

COLOR_WALL = (40, 40, 40)
COLOR_PATH = (240, 240, 240)
COLOR_START = (46, 204, 113)
COLOR_GOAL = (231, 76, 60)
COLOR_VISITED = (100, 180, 240)
COLOR_FINAL_PATH = (255, 165, 0)

# ==========================================
# 2. THUẬT TOÁN TẠO MÊ CUNG (DFS + BACKTRACKING)
# ==========================================
def generate_random_maze(rows, cols):
    """
    Tạo mê cung ngẫu nhiên bằng DFS.
    Quy ước: 1 là Tường, 0 là Đường đi.
    """
    # Khởi tạo toàn bộ là tường
    maze = [[1 for _ in range(cols)] for _ in range(rows)]
    
    def is_valid(r, c):
        return 0 <= r < rows and 0 <= c < cols

    # Đào đường (DFS)
    stack = [(0, 0)]
    maze[0][0] = 0

    while stack:
        r, c = stack[-1]
        
        # Tìm các ô hàng xóm cách 2 bước (để chừa ra bức tường ở giữa)
        neighbors = []
        for dr, dc in [(-2, 0), (2, 0), (0, -2), (0, 2)]:
            nr, nc = r + dr, c + dc
            if is_valid(nr, nc) and maze[nr][nc] == 1:
                neighbors.append((nr, nc))
        
        if neighbors:
            # Chọn ngẫu nhiên 1 hướng để đi
            next_r, next_c = random.choice(neighbors)
            # Phá tường ở giữa
            maze[(r + next_r) // 2][(c + next_c) // 2] = 0
            # Phá ô tiếp theo
            maze[next_r][next_c] = 0
            stack.append((next_r, next_c))
        else:
            stack.pop()

    # Đảm bảo điểm Goal luôn là đường đi
    maze[rows-1][cols-1] = 0
    
    # [QUAN TRỌNG] Phá thêm một số bức tường ngẫu nhiên để tạo nhiều đường đi
    # Nếu chỉ dùng DFS thuần, mê cung sẽ chỉ có duy nhất 1 đường (Perfect Maze).
    # Có nhiều đường đi mới thấy rõ sức mạnh của Heuristic trong A*.
    extra_paths = (rows * cols) // 15
    for _ in range(extra_paths):
        r = random.randint(1, rows - 2)
        c = random.randint(1, cols - 2)
        maze[r][c] = 0

    return maze


# ==========================================
# 3. THUẬT TOÁN TÌM ĐƯỜNG (DIJKSTRA & A*)
# ==========================================
def manhattan_distance(p1, p2):
    return abs(p1[0] - p2[0]) + abs(p1[1] - p2[1])

def solve_maze(grid, start, goal, use_a_star=True):
    rows, cols = len(grid), len(grid[0])
    pq = []
    heapq.heappush(pq, (0, 0, start))

    came_from = {}
    g_score = {start: 0}
    visited_order = []

    while pq:
        f, current_g, current = heapq.heappop(pq)

        if current not in visited_order:
            visited_order.append(current)

        if current == goal:
            break

        for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
            neighbor = (current[0] + dr, current[1] + dc)
            r, c = neighbor

            if 0 <= r < rows and 0 <= c < cols and grid[r][c] == 0:
                tentative_g = current_g + 1

                if neighbor not in g_score or tentative_g < g_score[neighbor]:
                    g_score[neighbor] = tentative_g
                    came_from[neighbor] = current

                    h_score = manhattan_distance(neighbor, goal) if use_a_star else 0
                    f_score = tentative_g + h_score
                    
                    heapq.heappush(pq, (f_score, tentative_g, neighbor))

    path = []
    curr = goal
    if goal in came_from or goal == start:
        while curr:
            path.append(curr)
            curr = came_from.get(curr)
        path.reverse()

    return visited_order, path


# ==========================================
# 4. GIAO DIỆN MÔ PHỎNG VỚI PYGLET
# ==========================================
class MazeWindow(pyglet.window.Window):
    def __init__(self):
        super().__init__(COLS * CELL_SIZE, ROWS * CELL_SIZE + 60, "Dynamic Maze Solver: Dijkstra vs A*")
        self.batch = pyglet.graphics.Batch()
        self.rectangles = {}
        
        # Text hướng dẫn
        self.info_label = pyglet.text.Label(
            "Phim tat: [1] Dijkstra | [2] A* | [N] Me cung moi",
            font_name='Arial', font_size=12,
            x=10, y=self.height - 35,
            color=(255, 255, 255, 255)
        )

        self.start_node = (0, 0)
        self.goal_node = (ROWS - 1, COLS - 1)
        self.is_animating = False
        
        self.maze_grid = []
        self.visited_nodes = []
        self.final_path = []
        self.current_step = 0
        
        # Tạo mê cung lần đầu tiên
        self.init_new_maze()
        
        # Gọi hàm update_animation liên tục (30 FPS)
        pyglet.clock.schedule_interval(self.update_animation, 1/30.0)

    def init_new_maze(self):
        """Khởi tạo mê cung mới và reset giao diện"""
        self.maze_grid = generate_random_maze(ROWS, COLS)
        self.is_animating = False
        self.visited_nodes = []
        self.final_path = []
        self.current_step = 0
        self.info_label.text = "Me cung moi! An [1] chay Dijkstra hoac [2] chay A*"
        self.setup_grid_shapes()

    def setup_grid_shapes(self):
        """Tạo đối tượng hình chữ nhật một lần để tối ưu FPS"""
        self.rectangles.clear()
        maze_height = ROWS * CELL_SIZE

        for r in range(ROWS):
            for c in range(COLS):
                x = c * CELL_SIZE
                y = maze_height - (r + 1) * CELL_SIZE
                color = COLOR_WALL if self.maze_grid[r][c] == 1 else COLOR_PATH
                
                rect = shapes.Rectangle(x + 1, y + 1, CELL_SIZE - 2, CELL_SIZE - 2, color=color, batch=self.batch)
                self.rectangles[(r, c)] = rect
        
        # Cập nhật màu vĩnh viễn cho Start và Goal
        self.rectangles[self.start_node].color = COLOR_START
        self.rectangles[self.goal_node].color = COLOR_GOAL

    def reset_colors(self):
        """Khôi phục màu các ô về trạng thái ban đầu để chạy thuật toán khác"""
        for r in range(ROWS):
            for c in range(COLS):
                if (r, c) == self.start_node:
                    self.rectangles[(r, c)].color = COLOR_START
                elif (r, c) == self.goal_node:
                    self.rectangles[(r, c)].color = COLOR_GOAL
                else:
                    self.rectangles[(r, c)].color = COLOR_WALL if self.maze_grid[r][c] == 1 else COLOR_PATH

    def start_solving(self, use_a_star):
        self.reset_colors()
        self.visited_nodes, self.final_path = solve_maze(self.maze_grid, self.start_node, self.goal_node, use_a_star)
        self.current_step = 0
        self.is_animating = True
        
        alg_name = "A*" if use_a_star else "Dijkstra"
        self.info_label.text = f"Dang chay {alg_name} (Tong o phai duyet: {len(self.visited_nodes)})"

    def update_animation(self, dt):
        """Hàm này được pyglet gọi liên tục để tạo hiệu ứng animation"""
        # Nếu đang trong quá trình duyệt đồ thị
        if self.is_animating:
            # Chạy nhiều step cùng lúc để animation nhanh hơn (VD: 3 step/frame)
            steps_per_frame = 3 
            for _ in range(steps_per_frame):
                if self.current_step < len(self.visited_nodes):
                    r, c = self.visited_nodes[self.current_step]
                    if (r, c) != self.start_node and (r, c) != self.goal_node:
                        self.rectangles[(r, c)].color = COLOR_VISITED
                    self.current_step += 1
                else:
                    break
            
            # Khi đã duyệt xong, vẽ đường đi ngắn nhất
            if self.current_step >= len(self.visited_nodes):
                for r, c in self.final_path:
                    if (r, c) != self.start_node and (r, c) != self.goal_node:
                        self.rectangles[(r, c)].color = COLOR_FINAL_PATH
                
                self.is_animating = False

    def on_key_press(self, symbol, modifiers):
        if symbol == pyglet.window.key._1:
            self.start_solving(use_a_star=False)  # Chạy Dijkstra
        elif symbol == pyglet.window.key._2:
            self.start_solving(use_a_star=True)   # Chạy A*
        elif symbol == pyglet.window.key.N:
            self.init_new_maze()                  # Tạo mê cung mới

    def on_draw(self):
        self.clear()
        self.batch.draw()
        self.info_label.draw()

if __name__ == "__main__":
    window = MazeWindow()
    pyglet.app.run()
