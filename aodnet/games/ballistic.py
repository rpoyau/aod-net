
import math, zmq, random, time, sys
GID = random.randint(1,9999)
ctx = zmq.Context(); s=ctx.socket(zmq.REQ); s.connect("tcp://localhost:5555")
def step(angle_deg, v0=20.0, g=9.81):
    t_flight= 2*v0*math.sin(math.radians(angle_deg))/g
    x = v0*math.cos(math.radians(angle_deg))*t_flight
    return x
while True:
    ang = random.randrange(20,70)
    dist= step(ang)
    alpha=[('ball',GID,'angle',ang),('ball',GID,'ask')]
    s.send_json({"cmd":"tick","game":"ball","game_id":GID,
                 "alpha":alpha,"request_move":False})
    s.recv_json()
    time.sleep(0.1)
