
import zmq, math, time, random
ctx=zmq.Context(); s=ctx.socket(zmq.REQ); s.connect("tcp://localhost:5555")
gid=random.randint(1000,9000)
theta=0.0
while True:
    theta=(theta+0.2)% (2*math.pi)
    tag='ω=+' if random.random()<0.5 else 'ω=-'
    s.send_json({"cmd":"tick","game":"rot","game_id":gid,
                 "alpha":[('rot',gid,tag),('rot',gid,'ASK')],
                 "request_move":False})
    s.recv_json(); time.sleep(0.05)
