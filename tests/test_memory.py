import tempfile
import unittest
from pathlib import Path
from originml.memory import MemoryStore
from originml.conversation import build_context, Conversation
from originml.tokenizer import ByteTokenizer
from types import SimpleNamespace

class MemoryTests(unittest.TestCase):
    def test_persistence(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)/"memory.sqlite3"
            with MemoryStore(path) as store:
                store.remember("Python is useful")
                store.set_setting("identity","Origin")
            with MemoryStore(path) as store:
                self.assertEqual(store.search("Python")[0]["content"],"Python is useful")
                self.assertEqual(store.get_setting("identity"),"Origin")

    def test_edit_delete(self):
        with MemoryStore(":memory:") as store:
            i = store.remember("old")
            self.assertTrue(store.edit(i,"new"))
            self.assertEqual(store.search("new")[0]["id"],i)
            self.assertTrue(store.forget(i))
            self.assertEqual(store.memories(),[])

    def test_sessions(self):
        with MemoryStore(":memory:") as store:
            store.append("a","user","hello")
            store.append("b","assistant","other")
            store.append("a","assistant","hi")
            self.assertEqual([r["content"] for r in store.history("a")],["hello","hi"])
            store.clear_history("a")
            self.assertEqual(store.history("a"),[])
            self.assertEqual(len(store.history("b")),1)

    def test_context(self):
        t = ByteTokenizer()
        with MemoryStore(":memory:") as store:
            store.remember("Python is useful")
            store.remember("Cats are furry")
            store.set_setting("identity","Origin")
            store.append("a","user","Earlier")
            ids = build_context(store,t,"a","Python",200)
            text = t.decode(ids)
            self.assertIn("Python is useful",text)
            self.assertIn("Origin",text)
            self.assertIn("Earlier",text)
            self.assertNotIn("Cats",text)
            self.assertLessEqual(len(build_context(store,t,"a","Python",8)),8)

    def test_custom_instructions(self):
        t = ByteTokenizer()
        with MemoryStore(":memory:") as store:
            store.set_setting("custom_instructions","Be brief.")
            store.append("a","user","x"*200)
            ids = build_context(store,t,"a","Hello",64)
            self.assertIn("Instructions: Be brief.",t.decode(ids))
            self.assertIn("User: Hello",t.decode(ids))
            self.assertLessEqual(len(ids),64)
            store.set_setting("custom_instructions","")
            self.assertNotIn("Instructions:",t.decode(build_context(store,t,"a","Hello",64)))

    def test_reply(self):
        t = ByteTokenizer()
        class Model:
            vocab_size = 260
            config = SimpleNamespace(context_length=100)
            def generate(self,ids,**kwargs):
                return ids+t.encode("hi",eos=True)
        with MemoryStore(":memory:") as store:
            chat = Conversation(Model(),t,store)
            self.assertEqual(chat.reply("hello"),"hi")
            self.assertEqual(len(store.history("default")),2)
