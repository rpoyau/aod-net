class NodeTable:
    """Very small tag↔id bidirectional map."""
    def __init__(self):
        self.tag2id, self.id2tag = {}, {}
        self._next = 1
    def encode(self, tag):
        if tag not in self.tag2id:
            self.tag2id[tag] = self._next
            self.id2tag[self._next] = tag
            self._next += 1
        return self.tag2id[tag]
    def decode(self, nid):
        return self.id2tag.get(nid, None)
