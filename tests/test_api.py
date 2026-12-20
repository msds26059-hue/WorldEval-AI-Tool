"""Exercise the real local HTTP server, training and CSV upload routes."""
import json
import threading
import unittest
from urllib.request import Request,urlopen
from urllib.error import HTTPError
from http.server import ThreadingHTTPServer
from app import AppState,make_handler

class API(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.state=AppState();cls.server=ThreadingHTTPServer(('127.0.0.1',0),make_handler(cls.state))
        cls.url=f'http://127.0.0.1:{cls.server.server_port}'
        cls.thread=threading.Thread(target=cls.server.serve_forever,daemon=True);cls.thread.start()
    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown();cls.server.server_close();cls.thread.join(timeout=5)
    def test_startup_health(self):
        data=json.load(urlopen(self.url+'/health'));self.assertEqual(data['status'],'ok')
    def test_actual_dashboard_served(self):
        html=urlopen(self.url).read().decode();self.assertIn('WorldEval-TTDS',html);self.assertIn('Train selected model',html)
    def test_csv_upload_and_model_predict(self):
        sample=urlopen(self.url+'/sample').read()
        result=json.load(urlopen(Request(self.url+'/evaluate',data=sample,headers={'Content-Type':'text/csv'})))
        self.assertEqual(result['total'],360);self.assertEqual(len(result['policies']),6)
    def test_retrain_switch_algorithm(self):
        data=json.dumps({'algorithm':'random_forest'}).encode()
        result=json.load(urlopen(Request(self.url+'/train',data=data)))
        self.assertEqual(result['algorithm'],'random_forest');self.assertEqual(result['test_metrics']['n'],600)
    def test_malformed_csv_returns_400(self):
        with self.assertRaises(HTTPError) as context:urlopen(Request(self.url+'/evaluate',data=b'x,y\n1,2'))
        self.assertEqual(context.exception.code,400);self.assertIn('error',json.load(context.exception))
    def test_bad_training_algorithm_returns_400(self):
        with self.assertRaises(HTTPError) as context:urlopen(Request(self.url+'/train',data=b'{"algorithm":"magic"}'))
        self.assertEqual(context.exception.code,400)
    def test_empty_body_returns_400(self):
        with self.assertRaises(HTTPError) as context:urlopen(Request(self.url+'/evaluate',data=b''))
        self.assertEqual(context.exception.code,400)
    def test_path_traversal_unavailable(self):
        with self.assertRaises(HTTPError) as context:urlopen(self.url+'/../app.py')
        self.assertEqual(context.exception.code,404)

if __name__=='__main__':unittest.main()
