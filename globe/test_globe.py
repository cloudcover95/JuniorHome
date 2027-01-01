import json,os,sys,unittest
g=None
sys.path.insert(0,os.path.dirname(__file__))
import globe
V={k:True for k in ("manifest_complete","hashes_verified",
 "plane_private","no_pull_required","portal_registerable",
 "operator_present")}
P=[{"lat_e6":39_000_000,"lon_e6":-86_000_000,"name":"secretplace"},
   {"lat_e6":39_100_000,"lon_e6":-86_100_000},
   {"lat_e6":-33_000_000,"lon_e6":151_000_000,"kind":"camp"}]
class T(unittest.TestCase):
 def test_empty_kml(self):
  r=globe.parse_kml("<kml><Placemark><name/></Placemark>"
   "<Placemark><name/></Placemark></kml>")
  self.assertEqual((r["placemarks"],r["places"],r["empty"]),(2,[],True))
 def test_kml_coords(self):
  r=globe.parse_kml("<Placemark><coordinates>-86.5,39.1,0"
   "</coordinates></Placemark>")
  self.assertEqual(r["places"][0]["lat_e6"],39_100_000)
 def test_branch_dense(self):
  b=globe.branch(P,level=5)
  self.assertEqual(b["total"],3); self.assertEqual(b["nodes"][0]["count"],2)
 def test_node_no_names(self):
  n=globe.node(P); self.assertFalse(n["names_in_payload"])
  self.assertNotIn("secretplace",str(n["nodes"]))
 def test_project_visible(self):
  self.assertTrue(globe.project(0,0)["visible"])
  self.assertFalse(globe.project(0,179_000_000)["visible"])
 def test_float_refused(self):
  with self.assertRaises(ValueError):
   globe.place({"lat_e6":39.0,"lon_e6":0})
 def test_receipt_pore(self):
  r=globe.receipt(P,[1]*64,V); self.assertFalse(r["held"])
  v=dict(V); v["operator_present"]=False
  self.assertTrue(globe.receipt(P,[1]*64,v)["held"])
 def test_bench(self):
  b=globe.bench(); self.assertEqual(b["capacity_places"],3000)
  self.assertEqual(b,globe.bench()); self.assertFalse(b["flags"]["fetch"])
if __name__=="__main__": unittest.main()

class Layers213(unittest.TestCase):
 def test_layers_no_personal(self):
  spec={"layer_a":[{"lat_e6":0,"lon_e6":0,"name":"secret"}],
        "layer_b":[{"lat_e6":1000000,"lon_e6":1000000}]}
  r=globe.layers(spec)
  self.assertEqual(r["layer_ids"],["layer_a","layer_b"])
  self.assertEqual(r["combined"]["total"],2)
  self.assertFalse(r["personal_data_in_payload"])
  self.assertNotIn("secret",json.dumps(r))
 def test_layer_id_refused(self):
  for bad in ({"My List":[]},{"":[]},{"layer-a":[]},{}):
   with self.assertRaises(ValueError): globe.layers(bad)
 def test_swift_rails_guard(self):
  import pathlib
  src=(pathlib.Path(__file__).resolve().parents[3]
   /"exports/globe213/SwiftApp/Sources/Globe/GlobeView.swift")
  if not src.exists(): self.skipTest("export layout")
  t=src.read_text()
  for banned in ("import MapKit","import CoreLocation","URLSession","MKMapView"):
   self.assertNotIn(banned,t)
  self.assertIn("Canvas",t); self.assertIn("globe/1",t)
