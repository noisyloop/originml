from originml.memory import MemoryStore
from originml.conversation import build_context
from originml.tokenizer import ByteTokenizer

def main():
    with MemoryStore(":memory:") as store:
        store.set_setting("identity","Origin, a local AI")
        store.remember("The project uses Python.")
        store.append("demo","user","Hello")
        store.append("demo","assistant","Hi")
        tokenizer = ByteTokenizer()
        ids = build_context(store,tokenizer,"demo","What about Python?",256)
        print(tokenizer.decode(ids))

if __name__ == "__main__":
    main()
