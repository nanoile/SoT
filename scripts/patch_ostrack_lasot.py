#!/usr/bin/env python3
"""Patch OSTrack LaSOT loader to use sequences present on disk."""

from pathlib import Path

P = Path("/mnt/data/disk3/zyu_cv/repos/OSTrack/lib/test/evaluation/lasotdataset.py")
text = P.read_text()
marker = "def _scan_available_sequences(self):"
if marker in text:
    print("OSTrack lasot scan already patched")
    raise SystemExit(0)

scan_fn = '''
    def _scan_available_sequences(self):
        seqs = []
        if not os.path.isdir(self.base_path):
            return seqs
        for cat in sorted(os.listdir(self.base_path)):
            cat_path = os.path.join(self.base_path, cat)
            if not os.path.isdir(cat_path):
                continue
            for vid in sorted(os.listdir(cat_path)):
                gt = os.path.join(cat_path, vid, "groundtruth.txt")
                if os.path.isfile(gt):
                    seqs.append(vid)
        return seqs
'''
start = text.index("    def _get_sequence_list(self):")
end = text.index("\n    def __len__", start)
new_get = '''    def _get_sequence_list(self):
        scanned = self._scan_available_sequences()
        if scanned:
            return scanned
        sequence_list = ['airplane-1']
        return sequence_list
'''
if "import os\n" not in text[:200]:
    text = text.replace("import numpy as np\n", "import os\nimport numpy as np\n")
text = text[:start] + scan_fn + new_get + text[end:]
P.write_text(text)
print("Patched", P)
