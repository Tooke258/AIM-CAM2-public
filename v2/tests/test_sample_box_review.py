from pathlib import Path
import hashlib,json,sys,tempfile,threading,unittest,urllib.request,urllib.error
from unittest.mock import patch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from sample_box_review import ReviewStore,ConflictError,make_server

class BoxReviewTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.root=Path(self.tmp.name)
        (self.root/'images').mkdir();samples=[]
        for sid in ('s1','s2','s3'):
            image=self.root/'images'/(sid+'.png');image.write_bytes(b'test-image-'+sid.encode())
            samples.append(dict(sample_id=sid,image='images/'+image.name,image_size=[100,80],image_sha256=hashlib.sha256(image.read_bytes()).hexdigest(),role='unlabelled_candidate',source_session='campaign',source_frame_id=0,split_group='same_campaign'))
        self.manifest=self.root/'manifest.json';self.manifest.write_text(json.dumps(dict(schema='aim-yolo-unlabelled-pool-v1',samples=samples)))
        self.store=ReviewStore(self.root)
    def tearDown(self):self.tmp.cleanup()
    def positive(self):return dict(status='positive',boxes=[[10,20,30,40]],all_balls_confirmed=True,note='human checked')
    def test_gets_do_not_create_or_approve_annotations(self):
        self.assertEqual(self.store.state()['counts']['pending'],3)
        self.assertIsNone(self.store.item('s1')['review']);self.assertFalse(self.store.path.exists())
    def test_positive_persists_after_reopening_store(self):
        result=self.store.save('s1',self.positive(),0)
        self.assertTrue(result['saved']);fresh=ReviewStore(self.root)
        self.assertEqual(fresh.item('s1')['review']['boxes'],[[10.,20.,30.,40.]])
        self.assertEqual(fresh.state()['counts']['positive'],1)
    def test_empty_requires_explicit_confirmation(self):
        with self.assertRaises(ValueError):self.store.save('s1',dict(status='empty',boxes=[]),0)
        self.store.save('s1',dict(status='empty',boxes=[],empty_confirmed=True),0)
        result=self.store.export();label=Path(result['directory'])/'labels/s1.txt'
        self.assertEqual(label.read_text(),'')
    def test_positive_requires_whole_image_confirmation(self):
        value=self.positive();value['all_balls_confirmed']=False
        with self.assertRaises(ValueError):self.store.save('s1',value,0)
    def test_invalid_boxes_are_rejected(self):
        for box in [[-1,0,10,10],[0,0,101,10],[0,0,0,10],[0,0,float('nan'),10],[False,0,10,10]]:
            value=self.positive();value['boxes']=[box]
            with self.assertRaises(ValueError):self.store.save('s1',value,0)
        self.assertFalse(self.store.path.exists())
    def test_old_browser_revision_cannot_overwrite(self):
        self.store.save('s1',self.positive(),0)
        with self.assertRaises(ConflictError):self.store.save('s1',dict(status='draft',boxes=[]),0)
        self.assertEqual(ReviewStore(self.root).item('s1')['review']['status'],'positive')
    def test_failed_disk_save_does_not_commit_memory_or_destroy_previous(self):
        self.store.save('s1',self.positive(),0);before=self.store.path.read_bytes()
        with patch('sample_box_review.os.replace',side_effect=OSError('disk blocked')):
            with self.assertRaises(OSError):self.store.save('s1',dict(status='draft',boxes=[]),1)
        self.assertEqual(self.store.path.read_bytes(),before);self.assertEqual(self.store.data['revision'],1)
    def test_draft_skip_and_pending_are_excluded_from_export(self):
        self.store.save('s1',dict(status='draft',boxes=[[10,20,30,40]]),0)
        self.store.save('s2',dict(status='skip',boxes=[]),1)
        with self.assertRaises(ValueError):self.store.export()
        self.store.save('s3',self.positive(),2);result=self.store.export();out=Path(result['directory'])
        self.assertEqual(sorted(p.stem for p in (out/'labels').glob('*.txt')),['s3'])
        self.assertEqual((out/'labels/s3.txt').read_text(),'0 0.200000000 0.375000000 0.200000000 0.250000000\n')
        self.assertFalse(list(out.glob('*.yaml')));self.assertFalse(result['training_ready'])
    def test_image_changes_and_frozen_ids_cannot_be_saved(self):
        with self.assertRaises(ValueError):self.store.save('frozen-F330',self.positive(),0)
        self.store.image('s1').write_bytes(b'replaced')
        with self.assertRaises(ConflictError):self.store.save('s1',self.positive(),0)
    def test_manifest_change_does_not_reset_saved_reviews(self):
        self.store.save('s1',self.positive(),0)
        self.manifest.write_text(self.manifest.read_text()+' ')
        with self.assertRaises(ValueError):ReviewStore(self.root)
    def test_http_save_and_reload_use_disk_not_browser_memory(self):
        server=make_server(self.store,0);thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start()
        url='http://127.0.0.1:'+str(server.server_address[1])
        try:
            page=urllib.request.urlopen(url+'/').read();self.assertIn('钢球外框'.encode(),page)
            data=json.dumps(dict(sample_id='s1',review=self.positive(),revision=0)).encode()
            req=urllib.request.Request(url+'/api/save',data=data,headers={'Content-Type':'application/json','X-AIM-Review':'1'})
            self.assertTrue(json.load(urllib.request.urlopen(req))['saved'])
            saved=json.load(urllib.request.urlopen(url+'/api/item?id=s1'))
            self.assertEqual(saved['review']['status'],'positive')
            self.assertEqual(ReviewStore(self.root).data['records']['s1']['status'],'positive')
            with self.assertRaises(urllib.error.HTTPError):urllib.request.urlopen(url+'/image/../../secret')
        finally:server.shutdown();server.server_close();thread.join(2)

if __name__=='__main__':unittest.main()
