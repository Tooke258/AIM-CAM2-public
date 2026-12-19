from pathlib import Path
import tempfile,sys,hashlib,unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from parallel_glint_pipeline import pinned_model_sha256

class CandidateModelPinTests(unittest.TestCase):
    def test_candidate_requires_its_exact_explicit_pin(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'candidate.axmodel';p.write_bytes(b'candidate-fixture')
            digest=hashlib.sha256(p.read_bytes()).hexdigest()
            self.assertEqual(pinned_model_sha256(p,digest),digest)
            with self.assertRaises(ValueError):pinned_model_sha256(p)
            with self.assertRaises(ValueError):pinned_model_sha256(p,'0'*64)
            p.write_bytes(b'changed')
            with self.assertRaises(ValueError):pinned_model_sha256(p,digest)
    def test_malformed_pins_are_rejected_before_file_access(self):
        for v in ['abc','A'*64,True,123]:
            with self.assertRaises(ValueError):pinned_model_sha256(Path('does-not-exist'),v)

if __name__=='__main__':unittest.main()
