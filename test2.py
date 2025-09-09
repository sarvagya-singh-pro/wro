import socket
import matplotlib.pyplot as plt
import numpy as np
from collections import defaultdict
import time
from scipy.spatial import ConvexHull

HOST = '192.168.221.83'  # IP of your Raspberry Pi
PORT = 6000

print("🔌 Connecting to Raspberry Pi...")

sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
sock.connect((HOST, PORT))
print("✅ Connected!")
print("🔄 Collecting LIDAR data to map the area...")
print("💡 Let the LIDAR complete several full rotations for best results")

# Set up the plot for area mapping
plt.ion()
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 8))

# Raw point cloud plot
sc1 = ax1.scatter([], [], s=1, c='red', alpha=0.6)
ax1.set_xlim(-4000, 4000)
ax1.set_ylim(-4000, 4000)
ax1.set_aspect('equal')
ax1.set_title('Real-time LIDAR Points')
ax1.set_xlabel('X (mm)')
ax1.set_ylabel('Y (mm)')
ax1.grid(True, alpha=0.3)
ax1.scatter([0], [0], s=50, c='blue', marker='x', label='LIDAR')
ax1.legend()

# Density/occupancy map
ax2.set_xlim(-4000, 4000)
ax2.set_ylim(-4000, 4000)
ax2.set_aspect('equal')
ax2.set_title('Area Occupancy Map')
ax2.set_xlabel('X (mm)')
ax2.set_ylabel('Y (mm)')
ax2.grid(True, alpha=0.3)

# Data storage for mapping
all_points = []  # Store all valid points
grid_size = 50  # Grid cell size in mm
occupancy_grid = defaultdict(int)  # Count points per grid cell
angle_data = {}  # Store latest distance for each angle

# Path planning variables
coverage_path = []  # Store the calculated coverage path
path_calculated = False

# Statistics
total_points = 0
start_time = time.time()
last_update = time.time()

def calculate_boustrophedon_path(occupancy_grid, grid_size, robot_width=200):
    """
    Calculate a boustrophedon (lawn mower) coverage path
    robot_width: width of the robot/coverage tool in mm
    """
    if not occupancy_grid:
        return []
    
    # Get bounds of the mapped area
    grid_points = list(occupancy_grid.keys())
    x_coords = [p[0] for p in grid_points]
    y_coords = [p[1] for p in grid_points]
    
    min_x, max_x = min(x_coords), max(x_coords)
    min_y, max_y = min(y_coords), max(y_coords)
    
    # Create coverage path with boustrophedon pattern
    path = []
    
    # Calculate strip width (should be slightly less than robot width to ensure overlap)
    strip_width = int(robot_width * 0.8)  # 80% of robot width for some overlap
    
    # Generate path strips
    current_y = min_y
    going_right = True
    
    while current_y <= max_y:
        if going_right:
            # Left to right
            for x in range(min_x, max_x + grid_size, grid_size):
                # Check if this area has been mapped (has nearby points)
                if has_nearby_points(x, current_y, occupancy_grid, grid_size * 2):
                    path.append((x, current_y))
        else:
            # Right to left
            for x in range(max_x, min_x - grid_size, -grid_size):
                # Check if this area has been mapped (has nearby points)
                if has_nearby_points(x, current_y, occupancy_grid, grid_size * 2):
                    path.append((x, current_y))
        
        current_y += strip_width
        going_right = not going_right
    
    return path

def has_nearby_points(x, y, occupancy_grid, search_radius):
    """Check if there are mapped points within search_radius of (x,y)"""
    for (gx, gy) in occupancy_grid.keys():
        if abs(gx - x) <= search_radius and abs(gy - y) <= search_radius:
            return True
    return False

def calculate_boundary_following_path(occupancy_grid, grid_size):
    """
    Calculate a boundary-following coverage path using convex hull
    """
    if not occupancy_grid:
        return []
    
    # Get all mapped points
    grid_points = list(occupancy_grid.keys())
    
    if len(grid_points) < 3:
        return grid_points
    
    try:
        # Calculate convex hull of mapped area
        points_array = np.array(grid_points)
        hull = ConvexHull(points_array)
        hull_points = points_array[hull.vertices]
        
        # Create a path that follows the boundary
        boundary_path = hull_points.tolist()
        
        # Add return to start
        if boundary_path:
            boundary_path.append(boundary_path[0])
        
        return boundary_path
    except:
        # Fallback to simple path if hull calculation fails
        return grid_points[:10]  # Just return first 10 points

def draw_coverage_path(ax, path, path_type="boustrophedon"):
    """Draw the coverage path on the given axis"""
    if not path:
        return
    
    x_path = [p[0] for p in path]
    y_path = [p[1] for p in path]
    
    # Draw path with different colors/styles based on type
    if path_type == "boustrophedon":
        ax.plot(x_path, y_path, 'yellow', linewidth=3, alpha=0.8, 
                label='Coverage Path (Boustrophedon)', marker='o', markersize=2)
    else:
        ax.plot(x_path, y_path, 'orange', linewidth=3, alpha=0.8, 
                label='Boundary Path', marker='s', markersize=2)
    
    # Mark start and end points
    if len(path) > 0:
        ax.scatter(x_path[0], y_path[0], s=100, c='green', marker='s', 
                  label='Start', edgecolors='black', linewidth=2)
        if len(path) > 1:
            ax.scatter(x_path[-1], y_path[-1], s=100, c='red', marker='s', 
                      label='End', edgecolors='black', linewidth=2)

try:
    buffer = ""
    while True:
        # Receive data
        data = sock.recv(1024).decode()
        buffer += data
        
        # Process complete lines
        while '\n' in buffer:
            line, buffer = buffer.split('\n', 1)
            line = line.strip()
            
            if not line:
                continue
                
            try:
                # Parse angle and distance
                theta, dist = map(float, line.split(','))
                
                # Filter valid readings
                if dist <= 50 or dist > 6000:  # Skip very close or very far readings
                    continue
                
                # Convert to Cartesian coordinates
                rad = np.deg2rad(theta)
                x = dist * np.cos(rad)
                y = dist * np.sin(rad)
                
                # Store the point
                all_points.append((x, y))
                total_points += 1
                
                # Update occupancy grid
                grid_x = int(x // grid_size) * grid_size
                grid_y = int(y // grid_size) * grid_size
                occupancy_grid[(grid_x, grid_y)] += 1
                
                # Store latest distance for each angle (for anomaly detection)
                angle_key = int(theta)  # Round to nearest degree
                angle_data[angle_key] = dist
                
                # Update plots every 50 points for better performance
                if total_points % 50 == 0:
                    current_time = time.time()
                    
                    # Update real-time plot
                    if len(all_points) > 0:
                        recent_points = all_points[-2000:]  # Show last 2000 points
                        x_coords = [p[0] for p in recent_points]
                        y_coords = [p[1] for p in recent_points]
                        sc1.set_offsets(np.c_[x_coords, y_coords])
                    
                    # Update occupancy map every 5 seconds
                    if current_time - last_update > 5.0:
                        ax2.clear()
                        
                        if occupancy_grid:
                            # Create occupancy map
                            grid_points = list(occupancy_grid.keys())
                            counts = list(occupancy_grid.values())
                            
                            x_grid = [p[0] for p in grid_points]
                            y_grid = [p[1] for p in grid_points]
                            
                            # Color by density (more hits = more solid/reliable)
                            scatter = ax2.scatter(x_grid, y_grid, c=counts, s=20, 
                                               cmap='viridis', alpha=0.8)
                            
                            # Add colorbar
                            if not hasattr(ax2, '_colorbar_added'):
                                plt.colorbar(scatter, ax=ax2, label='Point Density')
                                ax2._colorbar_added = True
                            
                            # Calculate and draw coverage path
                            if len(occupancy_grid) > 20:  # Only calculate path when we have enough data
                                if not path_calculated or len(occupancy_grid) % 50 == 0:  # Recalculate periodically
                                    coverage_path = calculate_boustrophedon_path(occupancy_grid, grid_size)
                                    path_calculated = True
                                
                                # Draw the coverage path
                                if coverage_path:
                                    draw_coverage_path(ax2, coverage_path, "boustrophedon")
                        
                        ax2.set_xlim(-4000, 4000)
                        ax2.set_ylim(-4000, 4000)
                        ax2.set_aspect('equal')
                        ax2.set_title(f'Area Map with Coverage Path ({total_points} points)')
                        ax2.set_xlabel('X (mm)')
                        ax2.set_ylabel('Y (mm)')
                        ax2.grid(True, alpha=0.3)
                        ax2.scatter([0], [0], s=50, c='red', marker='x', label='LIDAR')
                        ax2.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
                        
                        last_update = current_time
                        
                        # Print statistics
                        elapsed = current_time - start_time
                        rate = total_points / elapsed if elapsed > 0 else 0
                        path_length = len(coverage_path) if coverage_path else 0
                        print(f"📊 Points: {total_points}, Rate: {rate:.1f} pts/sec, "
                              f"Grid cells: {len(occupancy_grid)}, Path waypoints: {path_length}")
                    
                    plt.draw()
                    plt.pause(0.001)
                    
            except ValueError as e:
                print(f"⚠️ Parse error: {e} | Line: '{line}'")
            except Exception as e:
                print(f"⚠️ Unexpected error: {e}")

except KeyboardInterrupt:
    print("🛑 Mapping stopped by user.")
except Exception as e:
    print(f"❌ Connection error: {e}")
finally:
    sock.close()
    
    # Final analysis and save
    print(f"\n📈 Final Statistics:")
    print(f"Total points collected: {total_points}")
    print(f"Grid cells mapped: {len(occupancy_grid)}")
    print(f"Area coverage: ~{len(occupancy_grid) * (grid_size/1000)**2:.1f} m²")
    
    # Final path calculation and display
    if occupancy_grid:
        final_coverage_path = calculate_shortest_coverage_path(occupancy_grid, grid_size)
        boundary_path = calculate_boundary_following_path(occupancy_grid, grid_size)
        
        # Calculate total distance for final path
        total_distance = 0
        if final_coverage_path and len(final_coverage_path) > 1:
            for i in range(len(final_coverage_path)-1):
                dx = final_coverage_path[i+1][0] - final_coverage_path[i][0]
                dy = final_coverage_path[i+1][1] - final_coverage_path[i][1]
                total_distance += (dx*dx + dy*dy)**0.5
        
        print(f"🗺️ Shortest coverage path calculated:")
        print(f"  - Optimized path: {len(final_coverage_path)} strategic waypoints")
        print(f"  - Total path distance: {total_distance/1000:.1f} meters")
        print(f"  - Average waypoint spacing: {total_distance/max(1,len(final_coverage_path)-1)/1000:.2f} meters")
        print(f"  - Boundary path: {len(boundary_path)} waypoints")
        
        # Show both paths on final plot
        if final_coverage_path:
            draw_coverage_path(ax2, final_coverage_path, "shortest")
        if boundary_path and len(boundary_path) > 2:
            draw_coverage_path(ax2, boundary_path, "boundary")
    
    # Save the map data (if needed)
    # save_map_data(all_points, occupancy_grid, angle_data, coverage_path)
    
    plt.ioff()
    plt.show()  # Keep the final plot open