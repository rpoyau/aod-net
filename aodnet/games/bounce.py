
import zmq, random, time
GID=random.randint(1,9999); ctx=zmq.Context(); s=ctx.socket(zmq.REQ)
s.connect("tcp://localhost:5555")
pos=[5,5]; vel=[1,-1]
for _ in range(200):
    pos=[pos[0]+vel[0], pos[1]+vel[1]]
    if pos[0] in (0,10): vel[0]*=-1; tag='bounceX'
    elif pos[1] in (0,10): vel[1]*=-1; tag='bounceY'
    else: tag='move'
    s.send_json({"cmd":"tick","game":"bounce","game_id":GID,
                 "alpha":[('bounce',GID,tag)],"request_move":False})
    s.recv_json(); time.sleep(0.05)
