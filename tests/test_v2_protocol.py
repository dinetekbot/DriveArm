import unittest
from v2_protocol import indices, final_cases
from v2_score import rank


class V2Protocol(unittest.TestCase):
    def test_balanced(self):
        bounds = [(0,4),(4,104),(104,107)]
        seq = indices(bounds,300)
        self.assertEqual(len(seq),300)
        self.assertEqual(set(seq),set(range(107)))
        self.assertEqual(seq[120:],indices(bounds,300)[120:])
        for i in range(0,300,3):
            block = seq[i:i+3]
            for a,b in bounds:
                self.assertEqual(sum(a<=x<b for x in block),1)

    def test_final(self):
        self.assertEqual(len(set(c.name for c in final_cases())),16)
        for c in final_cases():
            c.check()

    def test_selection(self):
        first = dict(clean=35,compliance=.99,precision=[1],rms=.12)
        self.assertGreater(rank(dict(first,clean=36,compliance=.93)),rank(first))
        self.assertGreater(rank(dict(first,rms=.1)),rank(first))
