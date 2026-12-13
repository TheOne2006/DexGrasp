import unittest,tempfile,json
from pathlib import Path
from unittest.mock import patch
from DexGrasp.data import tabletop_publication as publication
class PinnedPublications(unittest.TestCase):
 def test_unregistered_manifest_and_scale_rejected(self):
  with tempfile.TemporaryDirectory() as root:
   with self.assertRaises(ValueError):publication.verified_tabletop_publication(root,.2,dict(manifest_sha256='unregistered'))
   for digest in publication.PINNED_MANIFESTS:
    with self.assertRaises(ValueError):publication.verified_tabletop_publication(root,1.,dict(manifest_sha256=digest))
 def test_new_pinned_receipt_checks_manifest_and_immutable_stats(self):
  with tempfile.TemporaryDirectory() as root:
   p=Path(root);f=p/'part';f.write_bytes(b'frozen');(p/'manifest.json').write_text('{}')
   digest='57c606238623c8873e68c6c4cc7c9952e4ec4b0d8185b0f8d9e3e5823815a6f6';st=f.stat();identity={'deep':False,'samples':{'train':5}}
   receipt=dict(manifest_sha256=digest,files={'part':dict(bytes=st.st_size,mtime_ns=st.st_mtime_ns)},identity=identity)
   with self.assertRaises(ValueError):publication.verified_tabletop_publication(root,.2,receipt)
   with patch.object(publication,'sha256',return_value=digest):self.assertEqual(publication.verified_tabletop_publication(root,.2,receipt),identity)
   f.write_bytes(b'changed')
   with patch.object(publication,'sha256',return_value=digest):
    with self.assertRaises(ValueError):publication.verified_tabletop_publication(root,.2,receipt)

 def test_t3_pinned(self):
  self.assertIn('efde9264f677c0a38ef9e8acbe3d32b9073dcf4c57fe5f21202308ce89d1a3f5', publication.PINNED_MANIFESTS)
