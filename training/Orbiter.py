"""Nudge satellite into Mars orbit in pygame gravity simulation game."""
import math
import random
import numpy as np

class Satellite:
    """Satellite object that rotates to face planet & crashes & burns."""
    
    def __init__(self):
        self.x = random.randrange(315, 425)
        self.y = random.randrange(100,180)
        self.dx = -3
        self.dy = 0
        self.fuel = 100
        self.mass = 1
        self.distance = 0  # initializes distance between satellite & planet

    def thruster(self, dx, dy):
        """Execute actions associated with firing thrusters."""
        self.dx += dx
        self.dy += dy
        self.fuel -= 2    

    def check_keys(self,action):
        """Check if user presses arrow keys & call thruster() method."""
        if self.fuel > 0 and self.distance >= 60 and not (self.x >= 0 and self.x <= 400 and self.y >= 270 and self.y <= 370):
            if action == 0:
                return 1
            if action == 1:
                self.thruster(dx=0.05, dy=0)
            elif action == 2:
                self.thruster(dx=-0.05, dy=0)
            elif action == 3:
                self.thruster(dx=0, dy=-0.05)  
            elif action == 4:
                self.thruster(dx=0, dy=0.05)
            return -1
        return 0
            
    def locate(self, planet):
        """Calculate distance & heading to planet."""
        px, py = planet.x, planet.y
        dist_x = self.x - px
        dist_y = self.y - py
        self.distance = math.hypot(dist_x, dist_y)

    def path(self):
        """Update satellite's position & draw line to trace orbital path."""
        last_center = (self.x, self.y)
        self.x += self.dx
        self.y += self.dy

    def update(self, action):
        """Update satellite object during game."""
        reward = self.check_keys(action)
        self.path()
        return reward
            
class Planet:
    """Planet object that rotates & projects gravity field."""
    
    def __init__(self):
        super().__init__()
        self.mass = 2000 
        self.x = 400 
        self.y = 320

    def gravity(self, satellite):
        """Calculate impact of gravity on the satellite."""
        G = 1.0  # gravitational constant for game
        dist_x = self.x - satellite.x
        dist_y = self.y - satellite.y
        distance = math.hypot(dist_x, dist_y)     
        # normalize to a unit vector
        dist_x /= distance
        dist_y /= distance
        # apply gravity
        force = G * (satellite.mass * self.mass) / (math.pow(distance, 2))
        satellite.dx += (dist_x * force)
        satellite.dy += (dist_y * force)
        

def calc_eccentricity(satellite, planet, 
                          dt=1.0, 
                          pos_tol=1.0, 
                          vel_tol=0.01, 
                          max_steps=1000):
    """Simulate one orbit under gravity only.

    Returns (eccentricity, True if the orbit stays between 80 and 120 miles).
    """
    x0, y0 = satellite.x, satellite.y
    dx0, dy0 = satellite.dx, satellite.dy

    x1, y1, dx1, dy1 = (x0, y0, dx0, dy0)

    min_r = float('inf')
    max_r = 0.0

    for step in range(max_steps):
        G = 1.0  # gravitational constant for game
        dist_x = planet.x - x0
        dist_y = planet.y - y0
        distance = math.hypot(dist_x, dist_y)     
        # normalize to a unit vector
        dist_x /= distance
        dist_y /= distance
        # apply gravity
        force = G * (satellite.mass * planet.mass) / (math.pow(distance, 2))
        dx0 += (dist_x * force)
        dy0 += (dist_y * force)

        x0 += dx0 * dt
        y0 += dy0 * dt

        rx = x0 - planet.x
        ry = y0 - planet.y
        r = math.hypot(rx, ry)
        min_r = min(min_r, r)
        max_r = max(max_r, r)

        if (math.hypot(x0 - x1, y0 - y1) < pos_tol and
            math.hypot(dx0 - dx1, dy0 - dy1) < vel_tol):
            return (max_r-min_r)/(max_r+min_r), (max_r<=120 and min_r>=80)

    return (max_r-min_r)/(max_r+min_r), (max_r<=120 and min_r>=80)

class Orbiter:

    def __init__(self):
        # time-keeping
        self.fps = 30
        self.tick_count = 0

        # instantiate planet and satellite objects
        self.planet = Planet()
        self.sat = Satellite()    

        # for circular orbit verification
        self.dist_list = []
        self.eccentricity, self.dist_win = calc_eccentricity(self.sat, self.planet)
        self.reward = 0
        self.radio = (self.sat.x >= 0 and self.sat.x <= 400 and \
                      self.sat.y >= 270 and self.sat.y <= 370)
        self.win = 0

    def step(self, action):
        done = False
        self.reward = -1* (1001**(self.tick_count/300)-1)
        self.tick_count += 1
        self.dist_list.append(self.sat.distance)
        # get heading & distance to planet & apply gravity
        self.sat.locate(self.planet)
        self.planet.gravity(self.sat)
        if self.tick_count % 60 == 0 and self.sat.distance >= 160:
            alt_mean = sum(self.dist_list)/len(self.dist_list)
            self.reward += 160 - alt_mean
        elif self.tick_count % 60 == 0:
            alt_mean = sum(self.dist_list)/len(self.dist_list)
            self.reward += 250 - alt_mean
        # calculate orbital eccentricity
        self.reward += self.sat.update(action)
        self.radio = (self.sat.x >= 0 and self.sat.x <= 400 and \
                      self.sat.y >= 270 and self.sat.y <= 370)
        atmo_braking = False
        if self.sat.distance > 60 and self.sat.distance < 80:
            self.sat.dx /= 1.001
            self.sat.dy /= 1.001
            self.reward += 0.01
            atmo_braking = True
        if action != 0 or atmo_braking:
            temp_ecc = self.eccentricity
            self.eccentricity, self.dist_win = calc_eccentricity(self.sat, self.planet)
            self.reward += 20*(temp_ecc - self.eccentricity)
        if action == 0 and self.radio:
            self.reward += 5
        # Fuel/Altitude fail conditions
        if self.sat.fuel <= 0:
            done = True
            self.reward -= 1500
            self.reward += 10*(1 - self.eccentricity)
            self.reward += 160 - self.sat.distance
        elif self.sat.distance <= 60:
            done = True
            self.reward -= 1500
            self.reward += 10*(1 - self.eccentricity)
        if self.sat.distance > 60 and self.sat.distance < 80:
            self.sat.dx /= 1.001
            self.sat.dy /= 1.001
            self.reward += 0.01
        if self.eccentricity < 0.05 and self.dist_win:
            self.reward += 5000
            self.reward += 100*(0.06 - self.eccentricity)
            self.reward += 130 - self.sat.distance
            done = True

        return self.state(),np.float64(self.reward),done
        

    def state(self):
        return np.array([self.sat.x, self.sat.dx, self.sat.y, self.sat.dy, self.eccentricity, self.sat.distance, self.sat.fuel, self.radio])

    def reset(self):
        # instantiate planet and satellite objects
        self.planet = Planet()
        self.sat = Satellite()    

        # for circular orbit verification
        self.dist_list = []  
        self.eccentricity, self.dist_win = calc_eccentricity(self.sat, self.planet)
        self.reward = 0
        self.tick_count = 0
        return self.state()
