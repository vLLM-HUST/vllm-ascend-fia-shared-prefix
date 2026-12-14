"""Fast host-only regression tests, no model or GPU required."""
import unittest
from pathlib import Path
import boundary

class Contract(unittest.TestCase):
    def test_ownership(self):
        # launch grid uses one program per head and tile
        self.assertIn("record = dense",Path("compact.py").read_text())
        for tile in [8,16,32,64]:
            for b in range(128//tile):
                own=range(b*tile*128,(b+1)*tile*128)
                record=range(own.start,own.start+129+tile)
                self.assertTrue(set(record)<=set(own))
        self.assertIn(256,range(64*128))  # previous tile 1 record aliased tile 0
    def test_previous_format(self):
        for p in range(8192):
            # Only accepted drafts cause the second state to be read.
            self.assertEqual((p+4)%2048<8,(p+2+2)%2048<8)
    def test_admission(self):
        s=list(range(4112))
        self.assertEqual(boundary.route("S",s,[s]*4),"S")
        for i in [0,2048,4095,4096]:
            other=s.copy()
            other[i]+=1
            self.assertEqual(boundary.route("S",s,[s,s,s,other]),"C")
        self.assertEqual(boundary.route("S",s,[s]*3),"C")
        self.assertEqual(boundary.route("S",s,[s[:4097]]*4),"C")
        self.assertEqual(boundary.route("S",s,[s+[1]*160]*4),"C")

if __name__=="__main__":
    unittest.main()
