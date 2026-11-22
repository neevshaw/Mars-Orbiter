"""Nudge satellite into Mars orbit in pygame gravity simulation game."""
import warnings
import numpy as np
warnings.filterwarnings('ignore')
import os
import math
import random
os.environ['PYGAME_HIDE_SUPPORT_PROMPT'] = '1'
os.environ['SDL_VIDEO_WINDOW_POS'] = 'center'  # set game window origin
import pygame as pg
import sys
import time

WHITE = (255, 255, 255)
BLACK = (0, 0, 0)
RED = (255, 0, 0)
GREEN = (0, 255, 0)
LT_BLUE = (173, 216, 230)
LIB_PATH = os.path.dirname(os.path.abspath(__file__))
fullscreen = False
high_score = 0
model = None
model_dx = 0
class Satellite(pg.sprite.Sprite):
    """Satellite object that rotates to face planet & crashes & burns."""
    
    def __init__(self, background, dx):
        super().__init__()
        self.background = background
        self.image_sat = pg.image.load(LIB_PATH + "/assets/satellite.png").convert()
        self.image_crash = pg.image.load(LIB_PATH + "/assets/satellite_crash_40x33.png").convert()
        self.image = self.image_sat
        self.rect = self.image.get_rect()
        self.image.set_colorkey(BLACK)  # sets transparent color
        self.x = random.randrange(315, 425)
        self.y = random.randrange(100, 180)
        self.dx = dx
        self.dy = 0
        self.heading = 0  # initializes dish orientation
        self.fuel = 100
        self.mass = 1
        self.e = False
        self.ai = False
        self.action = 0
        self.distance = 0  # initializes distance between satellite & planet
        self.thrust = pg.mixer.Sound(LIB_PATH + '/assets/thrust_audio.ogg')
        self.thrust.set_volume(0)  # valid values are 0-1

    def thruster(self, dx, dy):
        """Execute actions associated with firing thrusters."""
        self.dx += dx
        self.dy += dy
        self.fuel -= 2
        self.thrust.play()     

    def check_keys(self):
        """Check if user presses arrow keys & call thruster() method."""
        keys = pg.key.get_pressed()
        e = False
        # fire thrusters
        if self.fuel > 0 and self.distance >= 60 and not (self.x >= 0 and self.x <= 400 and self.y >= 270 and self.y <= 370):
            if (not self.ai and keys[pg.K_RIGHT]) or (self.ai and self.action == 1):
                self.thruster(dx=0.05, dy=0)
                e = True
            elif (not self.ai and keys[pg.K_LEFT]) or (self.ai and self.action == 2):
                self.thruster(dx=-0.05, dy=0)
                e = True
            elif (not self.ai and keys[pg.K_UP]) or (self.ai and self.action == 3):
                self.thruster(dx=0, dy=-0.05)
                e = True
            elif (not self.ai and keys[pg.K_DOWN]) or (self.ai and self.action == 4):
                self.thruster(dx=0, dy=0.05)
                e = True
        self.e = e
            
    def locate(self, planet):
        """Calculate distance & heading to planet."""
        px, py = planet.x, planet.y
        dist_x = self.x - px
        dist_y = self.y - py
        # get direction to planet to point dish
        planet_dir_radians = math.atan2(dist_x, dist_y)
        self.heading = planet_dir_radians * 180 / math.pi
        self.heading -= 90  # sprite is traveling tail-first       
        self.distance = math.hypot(dist_x, dist_y)

    def rotate(self):
        """Rotate satellite using degrees so dish faces planet."""
        self.image = pg.transform.rotate(self.image_sat, self.heading)
        self.rect = self.image.get_rect()

    def path(self):
        """Update satellite's position & draw line to trace orbital path."""
        last_center = (self.x, self.y)
        self.x += self.dx
        self.y += self.dy
        pg.draw.line(self.background, WHITE, last_center, (self.x, self.y))

    def update(self):
        """Update satellite object during game."""
        self.check_keys()
        self.rotate()
        self.path()
        self.rect.center = (self.x, self.y)        
        # change image to fiery red if in atmosphere
        if self.dx == 0 and self.dy == 0:
            self.image = self.image_crash
            self.image = pg.transform.rotate(self.image_crash, self.heading)
            self.image.set_colorkey(BLACK)
            
class Planet(pg.sprite.Sprite):
    """Planet object that rotates & projects gravity field."""
    
    def __init__(self):
        super().__init__()
        self.image_mars = pg.image.load(LIB_PATH + "/assets/mars.png").convert()
        self.image_water = pg.image.load(LIB_PATH + "/assets/mars_water.png").convert() 
        self.image_copy = pg.transform.scale(self.image_mars, (100, 100)) 
        self.image_copy.set_colorkey(BLACK) 
        self.rect = self.image_copy.get_rect()
        self.image = self.image_copy
        self.mass = 2000 
        self.x = 400 
        self.y = 320
        self.rect.center = (self.x, self.y)
        self.angle = math.degrees(0)
        self.rotate_by = math.degrees(0.01)

    def rotate(self):
        """Rotate the planet image with each game loop."""
        last_center = self.rect.center
        self.image = pg.transform.rotate(self.image_copy, self.angle)
        self.rect = self.image.get_rect()
        self.rect.center = last_center
        self.angle += self.rotate_by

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
        return satellite.dx, satellite.dy
        
    def update(self):
        """Call the rotate method."""
        self.rotate()

def calc_eccentricity(satellite, planet, 
                          dt=1.0, 
                          pos_tol=1.0, 
                          vel_tol=0.01, 
                          max_steps=4000):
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

def instruct_label(screen, text, color, x, y):
    """Take screen, list of strings, color, & origin & render text to screen."""
    instruct_font = pg.font.SysFont(None, 25)
    line_spacing = 22
    for index, line in enumerate(text):
        label = instruct_font.render(line, True, color, BLACK)
        screen.blit(label, (x, y + index * line_spacing))

def box_label(screen, text, color, dimensions):
    """Make fixed-size label from screen, text & left, top, width, height."""
    readout_font = pg.font.SysFont(None, 27)
    base = pg.Rect(dimensions)
    pg.draw.rect(screen, color, base, 0)
    label = readout_font.render(text, True, BLACK)
    label_rect = label.get_rect(center=base.center)
    screen.blit(label, label_rect)

def mapping_on(planet):
    """Show soil moisture image on Mars."""
    last_center = planet.rect.center
    planet.image_copy = pg.transform.scale(planet.image_water, (100, 100))
    planet.image_copy.set_colorkey(BLACK)
    planet.rect = planet.image_copy.get_rect()
    planet.rect.center = last_center

def mapping_off(planet):
    """Restore normal planet image."""
    planet.image_copy = pg.transform.scale(planet.image_mars, (100, 100))
    planet.image_copy.set_colorkey(BLACK)

def cast_shadow(screen, width):
    """Add optional terminator & shadow behind planet to screen."""
    shadow = pg.Surface((width, 100), flags=pg.SRCALPHA)  # tuple is w,h
    shadow.fill((0, 0, 0, 210))  # last number sets transparency
    screen.blit(shadow, (0, 270))  # tuple is top left coordinates

def preprocess_state_for_model(sat, planet, ecc) -> np.ndarray:
    # Matches TrainOrbiter.preprocess_state()
    x = float(sat.x)
    y = float(sat.y)
    dx = float(sat.dx)
    dy = float(sat.dy)

    rx_pix = x - float(planet.x)
    ry_pix = y - float(planet.y)
    dist = float(math.hypot(rx_pix, ry_pix))
    r_pix = float(dist + 1e-6)

    rx = rx_pix / 400.0
    ry = ry_pix / 320.0

    vx = dx / 10.0
    vy = dy / 10.0

    e = ecc

    # distance feature (target ~100)
    d = (dist - 100.0) / 100.0

    f = float(sat.fuel) / 100.0

    radio = (x >= 0 and x <= 400 and \
             y >= 270 and y <= 370)
    return np.array([rx, vx, ry, vy, e, d, f], dtype=np.float32)

def choose_ai_action(state):
    global model, model_dx
    if model_dx == -1:
        state[0:2] = - state[0:2]
    q = model(state[None, :], training=False).numpy()[0]
    action = int(np.argmax(q))
    if model_dx == -1:
        if action == 1:
            action = 2
        elif action == 2:
            action = 1
    return action


def play_MarsOrbiter(start_ai=None):
    """Set-up labels & instructions, create objects & run the game loop."""
    global fullscreen, high_score, model, model_pos, model_neg, model_dx, load_model
    if start_ai == None:
        start_ai = False
        game_ai = False
    else:
        game_ai = True
    

    intro_text = [
        ' The Mars Orbiter experienced an error during Orbit insertion.',
        ' Use thrusters to correct to a circular mapping orbit without',
        ' running out of propellant or burning up in the atmosphere.'
        ]
 
    instruct_text1 = [
        'Orbital altitude must be within 80-120 miles',
        'Orbital Eccentricity must be < 0.05',
        'Avoid top of atmosphere at 68 miles'    
        ]

    instruct_text2 = [
        'Left Arrow = Decrease Dx', 
        'Right Arrow = Increase Dx', 
        'Up Arrow = Decrease Dy', 
        'Down Arrow = Increase Dy', 
        'Space Bar = Clear Path',
        'Escape = Exit Full Screen'        
        ]  
    
    # instantiate planet and satellite objects
    ai = start_ai
    
    init_dx= random.choice([-3,3])
    
    if game_ai:
        try:
            lm = load_model
        except:
            from tensorflow.keras.models import load_model
            model = load_model(LIB_PATH +"/mars_orbiter_dqn.keras")
        model_dx = 1 if init_dx > 0 else -1

    
    # time-keeping
    clock = pg.time.Clock()
    fps = 30
    tick_count = 0
    pg.init()
    
    if fullscreen:
        window = pg.display.set_mode((800, 645), pg.FULLSCREEN)  #full screen
    else:
        window = pg.display.set_mode((800, 645))  # exit full screen

    screen = pg.Surface((800,645)).convert()
    pg.display.set_caption("Mars Orbiter")
    background = pg.Surface(screen.get_size())
    
    # enable sound mixer
    
    patch = pg.image.load(LIB_PATH + "/assets/mgspatch_fixed.png").convert_alpha()
    patch_copy = pg.transform.scale(patch, (500, 500))
    patch_rect = patch_copy.get_rect()
    patch = patch_copy
    patch_rect.center = (screen.get_width()/2, screen.get_height()/2)
    screen.blit(patch, patch_rect)
    screen_rect = window.get_rect()         # actual fullscreen size & position
    dest = screen.get_rect(center=screen_rect.center)
    window.fill((0, 0, 0))                  # black bars around it if needed
    window.blit(screen, dest)
    pg.display.flip()
    
    start = pg.time.get_ticks()
    pg.mixer.init()
    planet = Planet()
    planet_sprite = pg.sprite.Group(planet)
    sat = Satellite(background, init_dx)
    sat.ai = ai
    sat_sprite = pg.sprite.Group(sat)
    eccentricity, dist_win = calc_eccentricity(sat, planet)
    while pg.time.get_ticks() - start < 2000:
        for e in pg.event.get():
            if e.type == pg.QUIT:
                pg.display.quit()
                pg.quit()
                sys.exit()
        clock.tick(fps)
    pg.event.clear()
    

    # for soil moisture mapping functionality
    mapping_enabled = False
    
    running = True
    score = 0
    condition = RED
    starttime = pg.time.get_ticks()
    helptime = 0
    starthelptime = 0
    endhelptime = 0
    hlp = False
    ps = False
    change = 2
    hlptxt = False
    while running:
        clock.tick(fps)
        atmo_braking = False
        if not hlp and not ps:
            tick_count += 1
        # get keyboard input
        for event in pg.event.get():
            if event.type == pg.QUIT:  # close window
                running = False
                pg.display.quit()
                pg.quit()
                sys.exit()
            elif event.type == pg.KEYDOWN and (event.key == pg.K_f or event.key == pg.K_ESCAPE):
                if fullscreen:
                    window = pg.display.set_mode((800, 645))  # exit full screen
                    change += 1
                else:
                    window = pg.display.set_mode((800, 645), pg.FULLSCREEN)  #full screen
                fullscreen =  not fullscreen
            elif event.type == pg.KEYDOWN and event.key == pg.K_SPACE and not hlp and not ps:
                background.fill(BLACK)  # clear path
            elif event.type == pg.KEYDOWN and event.key == pg.K_h and not ps:
                hlp = not hlp
                if hlp:
                    starthelptime = pg.time.get_ticks()
                else:
                    endhelptime = pg.time.get_ticks()
                    helptime += endhelptime - starthelptime
            elif event.type == pg.KEYDOWN and event.key == pg.K_p and not hlp:
                ps = not ps
                if ps:
                    starthelptime = pg.time.get_ticks()
                else:
                    endhelptime = pg.time.get_ticks()
                    helptime += endhelptime - starthelptime
            elif event.type == pg.KEYDOWN and event.key == pg.K_a and not hlp and not ps:
                if game_ai:
                    ai = not ai
                    sat.ai = not sat.ai
            elif event.type == pg.KEYDOWN and event.key == pg.K_r and not hlp and not ps:
                if game_ai:
                    play_MarsOrbiter(start_ai=ai)
                else:
                    play_MarsOrbiter()
            elif event.type == pg.KEYDOWN and event.key == pg.K_s and not hlp and not ps:
                sat.thrust.set_volume(0.07-sat.thrust.get_volume())
            elif event.type == pg.KEYUP and not hlp:
                sat.thrust.stop()  # stop sound
                mapping_off(planet)  # turn-off moisture map view
            elif mapping_enabled:
                if event.type == pg.KEYDOWN and event.key == pg.K_m and not hlp and not ps:
                    mapping_on(planet)

        # get heading & distance to planet & apply gravity
        if not hlp and not ps:
            sat.locate(planet)
            if ai and not mapping_enabled and sat.distance > 60 and sat.fuel > 0:
                state = preprocess_state_for_model(sat, planet, eccentricity)
                action = choose_ai_action(state)
                sat.action = action
            atx, aty = planet.gravity(sat)
        else:
            atx, aty,  = 0, 0

        # re-blit background for drawing command - prevents clearing path
        screen.blit(background, (0, 0))
        
        # Fuel/Altitude fail conditions
        if sat.fuel <= 0:
            instruct_label(screen, ['Fuel Depleted!'], RED, 340, 195)
            sat.fuel = 0
            if sat.dx != 0:
                pass
            if sat.x <= 0 or sat.x >= screen.get_width():
                sat.dx = 0
                sat.dy = 0
            if sat.y <= 0 or sat.y >= (screen.get_height() - 10):
                change = 0
                sat.dx = 0
                sat.dy = 0
            if sat.distance <= 60:
                instruct_label(screen, ['Atmospheric Entry!'], RED, 320, 195)
                sat.dx = 0
                sat.dy = 0
        elif sat.distance <= 60:
            instruct_label(screen, ['Atmospheric Entry!'], RED, 320, 195)
            sat.dx -= atx
            sat.dy -= aty
        if sat.distance > 60 and sat.distance < 80:
            sat.dx /= 1.001
            sat.dy /= 1.001
            atmo_braking = True
        # enable mapping functionality
        if eccentricity < 0.05 and dist_win:
            if score == 0:
                score = sat.fuel + (120 - sat.distance) + 1000/((pg.time.get_ticks() - starttime - helptime)/1000)
                if score > high_score:
                    high_score = score
            map_instruct = ['Press & hold M to map soil moisture', 'Score: {:.0f}'.format(score)]
            instruct_label(screen, map_instruct, LT_BLUE, 250, 175)
            condition = WHITE
            mapping_enabled = True
        else:
            mapping_enabled = False
            condition = RED
        if change == 1:
            sat.dx = 0
            sat.dy = 0
        if not hlp and not ps and sat.distance > 60:
            planet_sprite.update()
        planet_sprite.draw(screen)
        if not hlp and not ps:
            if ai and mapping_enabled:
                sat.action = 0
            sat_sprite.update()
            if sat.e or atmo_braking:
                eccentricity, dist_win = calc_eccentricity(sat, planet)
        sat_sprite.draw(screen)

        if not hlp and not ps:
            time = pg.time.get_ticks()
        # display intro text for 7 seconds      
        if (time - starttime - helptime) <= 7000:  # time in milliseconds
            instruct_label(screen, intro_text, GREEN, 145, 100)

        # display telemetry and instructions
        box_label(screen, 'Dx', WHITE, (70, 20, 75, 20))
        box_label(screen, 'Dy', WHITE, (150, 20, 80, 20))
        box_label(screen, 'Altitude', condition, (240, 20, 160, 20))
        box_label(screen, 'Fuel', WHITE, (410, 20, 160, 20))
        box_label(screen, 'Eccentricity', condition, (580, 20, 150, 20))
        
        box_label(screen, '{:.1f}'.format(sat.dx), WHITE, (70, 50, 75, 20))     
        box_label(screen, '{:.1f}'.format(sat.dy), WHITE, (150, 50, 80, 20))
        box_label(screen, '{:.1f}'.format(sat.distance), condition, (240, 50, 160, 20))
        box_label(screen, '{}'.format(sat.fuel), WHITE, (410, 50, 160, 20))
        box_label(screen, '{:.8f}'.format(eccentricity), condition, (580, 50, 150, 20))

        instruct_label(screen, ['High Score: {:.0f}'.format(high_score)], WHITE, 20, 100)
        if game_ai:
            instruct_label(screen, [f'AI: {"ON" if ai else "OFF"}'], WHITE, 20, 130)
        instruct_label(screen, instruct_text1, WHITE, 10, 575)
        instruct_label(screen, instruct_text2, WHITE, 570, 510)
        if hlp:
            dim = pg.Surface((screen.get_width(), screen.get_height()), flags=pg.SRCALPHA)  # tuple is w,h
            dim.fill((0, 0, 0, 150))  # last number sets transparency
            screen.blit(dim, (0, 0))  # tuple is top left coordinates
            cast_shadow(screen, 400)
            info = pg.Rect((screen.get_width()/2 - 200, screen.get_height()/2 - 200, 400, 400))
            pg.draw.rect(screen, BLACK, info, 0)
            pg.draw.rect(screen, WHITE, info, 5)
        # add terminator & border
        elif ps:
            dim = pg.Surface((screen.get_width(), screen.get_height()), flags=pg.SRCALPHA)  # tuple is w,h
            dim.fill((0, 0, 0, 150))  # last number sets transparency
            screen.blit(dim, (0, 0))  # tuple is top left coordinates
            cast_shadow(screen, 400)
            box_label(screen, 'Paused', RED, (screen.get_width()/2 - 80, screen.get_height()/2 - 10, 160, 20))
        # add terminator & border
        else:
            cast_shadow(screen, 400)
        screen_rect = window.get_rect()         # actual fullscreen size & position
        dest = screen.get_rect(center=screen_rect.center)
        window.fill((0, 0, 0))                  # black bars around it if needed
        window.blit(screen, dest)
        
        pg.display.flip()

if __name__ == "__main__":
    play_MarsOrbiter()
