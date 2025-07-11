
import random, zmq, time
ctx=zmq.Context(); s=ctx.socket(zmq.REQ); s.connect("tcp://localhost:5555")
gid=random.randint(1,9999)
def draw(): return random.randint(1,10)
while True:
    hand=draw()+draw()
    tag='HIT' if hand<17 else 'STAND'
    s.send_json({"cmd":"tick","game":"bj","game_id":gid,
                 "alpha":[('bj',gid,'hand',hand),('bj',gid,tag)],
                 "request_move":False})
    s.recv_json(); time.sleep(0.2)
