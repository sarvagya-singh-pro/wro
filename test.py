import socket
import matplotlib.pyplot as plt
import numpy as np
from collections import defaultdict
import time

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

# Statistics
total_points = 0
start_time = time.time()
last_update = time.time()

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
                        
                        # Skip anomaly detection for now
                        
                        ax2.set_xlim(-4000, 4000)
                        ax2.set_ylim(-4000, 4000)
                        ax2.set_aspect('equal')
                        ax2.set_title(f'Area Map ({total_points} points)')
                        ax2.set_xlabel('X (mm)')
                        ax2.set_ylabel('Y (mm)')
                        ax2.grid(True, alpha=0.3)
                        ax2.scatter([0], [0], s=50, c='red', marker='x', label='LIDAR')
                        ax2.legend()
                        
                        last_update = current_time
                        
                        # Print statistics
                        elapsed = current_time - start_time
                        rate = total_points / elapsed if elapsed > 0 else 0
                        print(f"📊 Points: {total_points}, Rate: {rate:.1f} pts/sec, "
                              f"Grid cells: {len(occupancy_grid)}")
                    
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
    
    # Save the map data (if needed)
    # save_map_data(all_points, occupancy_grid, angle_data)
    
    plt.ioff()
    plt.show()  # Keep the final plot open
