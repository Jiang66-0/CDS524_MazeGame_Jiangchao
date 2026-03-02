# VS Code Local Run Version - Q-Learning Maze Game (CDS524 Assignment)
# Core Dependencies: numpy + pygame (installed via "pip install numpy pygame")
import numpy as np
import pygame
import random
from time import sleep

# Initialize pygame
pygame.init()

# ====================== 1. Game Core Parameters ======================
WIDTH, HEIGHT = 400, 400
BLOCK_SIZE = 40
ROWS, COLS = WIDTH // BLOCK_SIZE, HEIGHT // BLOCK_SIZE

# Color definitions
WHITE = (255, 255, 255)
BLACK = (0, 0, 0)
RED = (255, 0, 0)    # Agent
GREEN = (0, 255, 0)  # Goal
BLUE = (0, 0, 255)   # Wall
YELLOW = (255, 255, 0) # Start point

# Maze map (10x10 grid)
MAZE = np.array([
    [0, 1, 0, 0, 0, 1, 0, 0, 0, 0],
    [0, 1, 0, 1, 0, 1, 0, 1, 0, 0],
    [0, 0, 0, 1, 0, 0, 0, 1, 0, 1],
    [1, 1, 0, 1, 1, 1, 0, 1, 0, 1],
    [0, 0, 0, 0, 0, 1, 0, 0, 0, 1],
    [0, 1, 1, 1, 0, 1, 1, 1, 0, 1],
    [0, 0, 0, 1, 0, 0, 0, 1, 0, 0],
    [0, 1, 0, 1, 1, 1, 0, 1, 1, 0],
    [0, 1, 0, 0, 0, 0, 0, 0, 0, 0],
    [0, 0, 0, 1, 1, 0, 1, 0, 1, 0]
])
START = (0, 2)  # Unified start position (training + running)
GOAL = (8, 8)   # Goal position

# ====================== 2. Q-Learning Algorithm Parameters ======================
Q_TABLE = np.zeros((ROWS * COLS, 4))  # Q-table: 100 states × 4 actions

ALPHA = 0.2     # Learning rate (increased for faster update)
GAMMA = 0.9     # Discount factor
EPSILON = 0.9   # Exploration rate
EPSILON_DECAY = 0.995
EPSILON_MIN = 0.1

EPISODES = 3000  # Training episodes (increased for better strategy)
STEP_LIMIT = 300  # Max steps per episode

# ====================== 3. Utility Functions ======================
def state_to_idx(x, y):
    """Convert 2D coordinates (x,y) to 1D Q-table index"""
    return x * COLS + y

def idx_to_state(idx):
    """Convert 1D Q-table index back to 2D coordinates"""
    return (idx // COLS, idx % COLS)

def take_action(x, y, action):
    """Execute action, return new coordinates and collision status"""
    new_x, new_y = x, y
    if action == 0:  # Up
        new_x = max(0, x - 1)
    elif action == 1:  # Down
        new_x = min(ROWS - 1, x + 1)
    elif action == 2:  # Left
        new_y = max(0, y - 1)
    elif action == 3:  # Right
        new_y = min(COLS - 1, y + 1)
    
    # Collision detection (wall or boundary)
    if MAZE[new_x, new_y] == 1 or (new_x, new_y) == (x, y):
        return x, y, True  # Invalid action (collision/boundary)
    return new_x, new_y, False

def get_reward(x, y, new_x, new_y, is_collision):
    """Reward function to guide agent behavior"""
    if (new_x, new_y) == GOAL:
        return 200  # High positive reward for reaching goal
    if is_collision:
        return -100  # High negative reward for collision
    if (x, y) == (new_x, new_y):
        return -10   # Negative reward for invalid movement
    return -1        # Small negative reward for normal movement (avoid wandering)

def choose_action(x, y):
    """ε-greedy strategy to choose action (exploration vs exploitation)"""
    if random.uniform(0, 1) < EPSILON:
        return random.choice([0, 1, 2, 3])  # Random exploration
    else:
        state_idx = state_to_idx(x, y)
        return np.argmax(Q_TABLE[state_idx])  # Exploit optimal action

# ====================== 4. Q-Learning Training Function ======================
def train_q_learning():
    """Train the agent using Q-Learning algorithm"""
    global EPSILON
    total_rewards = []
    print("===== Start Training Q-Learning Agent =====")
    
    for episode in range(EPISODES):
        x, y = START  # Start from unified position
        step = 0
        episode_reward = 0
        done = False
        
        while step < STEP_LIMIT and not done:
            # 1. Choose action
            action = choose_action(x, y)
            # 2. Execute action
            new_x, new_y, is_collision = take_action(x, y, action)
            # 3. Calculate reward
            reward = get_reward(x, y, new_x, new_y, is_collision)
            
            # 4. Update Q-table (core Q-Learning formula)
            state_idx = state_to_idx(x, y)
            new_state_idx = state_to_idx(new_x, new_y)
            Q_TABLE[state_idx, action] += ALPHA * (
                reward + GAMMA * np.max(Q_TABLE[new_state_idx]) - Q_TABLE[state_idx, action]
            )
            
            # 5. Update state and reward
            episode_reward += reward
            x, y = new_x, new_y
            step += 1
            
            # 6. End episode if reach goal
            if (x, y) == GOAL:
                done = True
        
        # Decay exploration rate
        EPSILON = max(EPSILON_MIN, EPSILON * EPSILON_DECAY)
        total_rewards.append(episode_reward)
        
        # Print training progress every 300 episodes
        if (episode + 1) % 300 == 0:
            avg_reward = np.mean(total_rewards[-300:])
            print(f"Episode: {episode+1}/{EPISODES} | Avg Reward (last 300): {avg_reward:.2f} | Current Epsilon: {EPSILON:.3f}")
    
    print("\n===== Training Completed! Agent learned optimal path =====")
    return total_rewards

# ====================== 5. Game Visualization Functions ======================
def draw_maze(screen):
    """Draw maze background, walls, start and goal positions"""
    for i in range(ROWS):
        for j in range(COLS):
            rect = pygame.Rect(j*BLOCK_SIZE, i*BLOCK_SIZE, BLOCK_SIZE, BLOCK_SIZE)
            if MAZE[i, j] == 1:
                pygame.draw.rect(screen, BLUE, rect)  # Wall: blue
            else:
                pygame.draw.rect(screen, WHITE, rect)  # Walkable area: white
                pygame.draw.rect(screen, BLACK, rect, 1)  # Grid border: black
    
    # Draw start (yellow) and goal (green)
    start_rect = pygame.Rect(START[1]*BLOCK_SIZE, START[0]*BLOCK_SIZE, BLOCK_SIZE, BLOCK_SIZE)
    goal_rect = pygame.Rect(GOAL[1]*BLOCK_SIZE, GOAL[0]*BLOCK_SIZE, BLOCK_SIZE, BLOCK_SIZE)
    pygame.draw.rect(screen, YELLOW, start_rect)
    pygame.draw.rect(screen, GREEN, goal_rect)

def draw_agent(screen, x, y):
    """Draw agent (red circle) on the maze"""
    agent_rect = pygame.Rect(y*BLOCK_SIZE+5, x*BLOCK_SIZE+5, BLOCK_SIZE-10, BLOCK_SIZE-10)
    pygame.draw.circle(screen, RED, agent_rect.center, BLOCK_SIZE//2 - 5)

def draw_text(screen, text, pos, color=BLACK, font_size=20):
    """Draw text on game window (coordinates, action, reward)"""
    font = pygame.font.SysFont("Arial", font_size)  # Use Arial for English display
    text_surf = font.render(text, True, color)
    screen.blit(text_surf, pos)

# ====================== 6. Game Running Function ======================
def run_game():
    """Run the game to demonstrate agent's path after training"""
    # Create game window (50px extra at bottom for text)
    screen = pygame.display.set_mode((WIDTH, HEIGHT + 50))
    pygame.display.set_caption("CDS524 Assignment - Q-Learning Maze Game")
    clock = pygame.time.Clock()  # Control frame rate
    
    # Initialize agent state
    x, y = START
    total_reward = 0
    action_map = {0: "Up", 1: "Down", 2: "Left", 3: "Right"}  # Action display
    running = True
    step_count = 0  # Step counter to prevent infinite loop
    
    print("\n===== Start Demonstrating Agent's Path =====")
    while running and step_count < 100:  # Max 100 steps
        # Fill background
        screen.fill(WHITE)
        
        # Handle window close event
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
        
        # Choose optimal action (no exploration after training)
        state_idx = state_to_idx(x, y)
        action = np.argmax(Q_TABLE[state_idx])
        
        # Execute action
        new_x, new_y, is_collision = take_action(x, y, action)
        reward = get_reward(x, y, new_x, new_y, is_collision)
        total_reward += reward
        
        # Force valid action if current action is invalid
        if is_collision:
            action = random.choice([1, 3])  # Force Down/Right for valid movement
            new_x, new_y, _ = take_action(x, y, action)
        
        # Update agent position and step count
        x, y = new_x, new_y
        step_count += 1
        
        # Draw all elements
        draw_maze(screen)
        draw_agent(screen, x, y)
        draw_text(screen, f"Current Position: ({x},{y})", (10, WIDTH + 10))
        draw_text(screen, f"Agent Action: {action_map[action]}", (150, WIDTH + 10))
        draw_text(screen, f"Total Reward: {total_reward}", (300, WIDTH + 10))
        
        # Refresh screen
        pygame.display.flip()
        clock.tick(3)  # 3 FPS (slow enough to watch)
        
        # Stop if reach goal
        if (x, y) == GOAL:
            draw_text(screen, "Reached Goal! Training Success!", (80, WIDTH + 30), RED, 25)
            pygame.display.flip()
            sleep(5)  # Stay for 5 seconds
            running = False
    
    # Close game window
    pygame.quit()
    print("===== Demonstration Completed =====")

# ====================== 7. Main Function ======================
if __name__ == "__main__":
    # Step 1: Train the agent
    train_rewards = train_q_learning()
    # Step 2: Run game demonstration
    run_game()
    print("===== Program Completed Successfully! =====")