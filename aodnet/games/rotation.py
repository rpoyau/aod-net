import zmq, math, random
ctx=zmq.Context(); s=ctx.socket(zmq.REQ); s.connect("tcp://localhost:5555")
g='rotation';gid=random.randint(0,9999)
for t in range(360):
    theta=math.radians(t)
    alpha=[(g,gid,'THETA',round(theta,3))]
    s.send_json({'cmd':'tick','game':g,'game_id':gid,'alpha':alpha})
    s.recv_json()
