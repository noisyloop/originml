import tempfile
import unittest
from pathlib import Path
from originml.tokenizer import ByteTokenizer, CharacterTokenizer, BPETokenizer, BOS, EOS, UNK
from originml.language_data import LanguageDataset
from originml.data import DataLoader

class TokenizerTests(unittest.TestCase):
    def test_bytes(self):
        t = ByteTokenizer()
        text = "Hello 世界 🌍"
        self.assertEqual(t.decode(t.encode(text,bos=True,eos=True)),text)
        self.assertEqual(t.encode(""),[])
        self.assertEqual(t.encode("A"),[69])

    def test_character(self):
        t = CharacterTokenizer.train(["abc","世界"])
        self.assertEqual(t.decode(t.encode("a世界")),"a世界")
        self.assertEqual(t.encode("?"),[UNK])

    def test_bpe(self):
        corpus = ["banana banana"]*3
        t = BPETokenizer.train(corpus,270)
        self.assertGreater(t.vocab_size,260)
        self.assertLess(len(t.encode(corpus[0])),len(ByteTokenizer().encode(corpus[0])))
        for text in corpus+["unseen 🌍",""]:
            self.assertEqual(t.decode(t.encode(text)),text)
        self.assertEqual(t.merges,BPETokenizer.train(corpus,270).merges)

    def test_save_load(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/"tokenizer.json"
            for cls in (CharacterTokenizer,BPETokenizer):
                t = cls.train(["hello hello"])
                t.save(path)
                restored = cls.load(path)
                self.assertEqual(t.encode("hello"),restored.encode("hello"))

    def test_language_windows(self):
        t = ByteTokenizer()
        d = LanguageDataset(["abc","xyz"],t,2)
        self.assertEqual(len(d),6)
        self.assertEqual(d[0],([BOS,101],[101,102]))
        self.assertEqual(d[2][1][-1],EOS)
        self.assertEqual(d[3][0][0],BOS)
        self.assertEqual(len(next(iter(DataLoader(d,2)))),2)

    def test_invalid(self):
        with self.assertRaises(ValueError):
            BPETokenizer.train(["abc"],259)
        with self.assertRaises(ValueError):
            BPETokenizer([(0,4)])
        with self.assertRaises(ValueError):
            ByteTokenizer().decode([260])
