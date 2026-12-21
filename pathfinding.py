import math
import random
import heapq
import matplotlib.pyplot as plt
import time

# Constants
FLYING_AREA = {
    'min_lat': 40.227530,
    'max_lat': 40.238064,
    'min_lon': 28.998141,
    'max_lon': 29.013656
}

RESTRICTED_AREAS = [
    {'center': (40.231726, 29.008844), 'radius': 0.0023},
    {'center': (40.232091, 29.008218), 'radius': 0.003137},
    {'center': (40.231726, 29.004158), 'radius': 0.002563},
]

count = 0


def fast_distance_km(a, b):
    R = 6371  # Earth radius in km
    lat1, lon1 = map(math.radians, a)
    lat2, lon2 = map(math.radians, b)
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = math.sin(dlat/2)**2 + math.cos(lat1) * math.cos(lat2) * math.sin(dlon/2)**2
    c = 2 * math.atan2(math.sqrt(a), math.sqrt(1 - a))
    return R * c

def generate_restricted_areas(start, goal, num_areas=len(RESTRICTED_AREAS)):
    restricted_areas = []
    min_lat = min(start[0], goal[0])
    max_lat = max(start[0], goal[0])
    min_lon = min(start[1], goal[1])
    max_lon = max(start[1], goal[1])

    while len(restricted_areas) < num_areas:
        lat = round(random.uniform(min_lat, max_lat), 6)
        lon = round(random.uniform(min_lon, max_lon), 6)
        radius = round(random.uniform(0.002, 0.003), 6)
        restricted_areas.append({'center': (lat, lon), 'radius': radius + 0.0002})

    return restricted_areas

def generate_random_start_goal(min_distance_km=0.3):
    while True:
        start = (
            round(random.uniform(FLYING_AREA['min_lat'], FLYING_AREA['max_lat']), 6),
            round(random.uniform(FLYING_AREA['min_lon'], FLYING_AREA['max_lon']), 6)
        )
        goal = (
            round(random.uniform(FLYING_AREA['min_lat'], FLYING_AREA['max_lat']), 6),
            round(random.uniform(FLYING_AREA['min_lon'], FLYING_AREA['max_lon']), 6)
        )
        if fast_distance_km(start, goal) >= min_distance_km:
            return start, goal

def is_point_restricted(point, restricted_areas):
    for area in restricted_areas:
        distance = fast_distance_km(point, area['center'])
        if distance < area['radius'] * 111:
            return True
    return False

def shift_point_out_of_restricted_area(point, restricted_areas, flying_area):
    lat, lon = point
    shift_amount_lat = (FLYING_AREA['max_lat'] -  FLYING_AREA['min_lat']) / 2
    shift_amount_lon = ( FLYING_AREA['max_lon'] -  FLYING_AREA['min_lon']) / 2
    directions = [
        (shift_amount_lat, 0),
        (-shift_amount_lat, 0),
        (0, shift_amount_lon),
        (0, -shift_amount_lon),
        (shift_amount_lat, shift_amount_lon),
        (-shift_amount_lat, shift_amount_lon),
        (shift_amount_lat, -shift_amount_lon),
        (-shift_amount_lat, -shift_amount_lon),
    ]

    for dlat, dlon in directions:
        new_lat = round(lat + dlat, 6)
        new_lon = round(lon + dlon, 6)
        if (flying_area['min_lat'] <= new_lat <= flying_area['max_lat'] and
            flying_area['min_lon'] <= new_lon <= flying_area['max_lon']):
            new_point = (new_lat, new_lon)
            if not is_point_restricted(new_point, restricted_areas):
                return new_point
    return point

def a_star(start, goal, restricted_areas):
    global count
    def heuristic(a, b):
        return fast_distance_km(a, b)

    open_set = []
    heapq.heappush(open_set, (0, start))
    came_from = {}
    g_score = {start: 0}
    f_score = {start: heuristic(start, goal)}

    while open_set:
        _, current = heapq.heappop(open_set)

        if fast_distance_km(current, goal) < 0.01:
            path = []
            while current in came_from:
                path.append(current)
                current = came_from[current]
            path.append(start)
            return path[::-1]

        for neighbor in get_neighbors(current):
            if is_point_restricted(neighbor, restricted_areas):
                continue

            tentative_g_score = g_score[current] + fast_distance_km(current, neighbor)

            if neighbor not in g_score or tentative_g_score < g_score[neighbor]:
                came_from[neighbor] = current
                g_score[neighbor] = tentative_g_score
                f_score[neighbor] = tentative_g_score + heuristic(neighbor, goal)
                heapq.heappush(open_set, (f_score[neighbor], neighbor))
            count += 1

    return None




def get_neighbors(point):
    hassasiyet = 0.00004
    global count
    lat, lon = point
    neighbors = []
    for dlat in [-hassasiyet, 0, hassasiyet]:
        for dlon in [-hassasiyet, 0, hassasiyet]:
            if dlat == 0 and dlon == 0:
                continue
            new_lat = round(lat + dlat, 6)
            new_lon = round(lon + dlon, 6)
            if (FLYING_AREA['min_lat'] <= new_lat <= FLYING_AREA['max_lat'] and
                FLYING_AREA['min_lon'] <= new_lon <= FLYING_AREA['max_lon']):
                neighbors.append((new_lat, new_lon))
    return neighbors

def visualize_path(start, goal, path, restricted_areas):
    plt.figure(figsize=(5, 5))
    plt.plot(start[1], start[0], 'go', markersize=15, label='Start', markeredgecolor='black')
    plt.plot(goal[1], goal[0], 'ro', markersize=15, label='Goal', markeredgecolor='black')
    for area in restricted_areas:
        circle = plt.Circle((area['center'][1], area['center'][0]), area['radius'], color='r', alpha=0.3)
        plt.gca().add_patch(circle)
    if path:
        path_lons, path_lats = zip(*[(lon, lat) for lat, lon in path])
        plt.plot(path_lons, path_lats, 'b-', linewidth=1, label='Path')
        waypoints = path[::10]
        if len(waypoints) > 0:
            wp_lons, wp_lats = zip(*[(lon, lat) for lat, lon in waypoints])
            plt.scatter(wp_lons, wp_lats, color='red', marker='^', s=100, label='Waypoints', edgecolors='black')
            for i, (lat, lon) in enumerate(waypoints):
                plt.text(lon, lat, f'{i+1}', ha='center', va='bottom', fontsize=8, weight='bold')
    plt.xlabel('Longitude')
    plt.ylabel('Latitude')
    plt.title('UAV Path with Waypoints')
    plt.legend(loc='upper right')
    plt.grid(True)
    plt.show()

def main():
    t1 = time.time()

    start, goal = generate_random_start_goal()
    
    #start = 40.22821956168822, 29.009162472265714
    #goal = 40.22822788692895, 29.00916194343069

    print(f"start: {start}      goal: {goal}")

    restricted_areas = generate_restricted_areas(start, goal, 3)
    
    #restricted_areas = RESTRICTED_AREAS

    if is_point_restricted(start, restricted_areas):
        print("Start point is inside a restricted area. Shifting out...")
        start = shift_point_out_of_restricted_area(start, restricted_areas, FLYING_AREA)
    if is_point_restricted(goal, restricted_areas):
        print("Goal point is inside a restricted area. Shifting out...")
        goal = shift_point_out_of_restricted_area(goal, restricted_areas, FLYING_AREA)
    path = a_star(start, goal, restricted_areas)
    if path:
        print("Path found! Coordinates traveled:")
        print(f"Restricted Areas: {restricted_areas}")
        print(f"Start and goal: {start}, {goal}")
        for coord in path:
            print(f"{coord[0]:.6f}, {coord[1]:.6f}")
            

        print(f"step: {len(path)}")
        duration = time.time() - t1
        print(f"duration: {duration}")
        visualize_path(start, goal, path, restricted_areas)
    else:
        print("No path found.")
        print(f"{FLYING_AREA}")
        print(f"restricted areas: {restricted_areas}")
        print(f"Start and goal: {start}, {goal}")

if __name__ == "__main__":
    main()