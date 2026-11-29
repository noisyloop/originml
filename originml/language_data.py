from .data import DataLoader

class LanguageDataset:
    """Fixed-length next-token windows, never crossing document boundaries."""
    def __init__(self, texts, tokenizer, context_length, stride=1):
        if type(context_length) is not int or context_length < 1 or type(stride) is not int or stride < 1:
            raise ValueError("Invalid window settings")
        self.documents = [tokenizer.encode(text,bos=True,eos=True) for text in texts]
        self.context_length = context_length
        self.windows = [(i,start) for i,ids in enumerate(self.documents)
                        for start in range(0,len(ids)-context_length,stride)]
        if not self.windows:
            raise ValueError("No complete training windows")

    def __len__(self):
        return len(self.windows)

    def __getitem__(self,index):
        doc,start = self.windows[index]
        ids = self.documents[doc]
        end = start+self.context_length
        return ids[start:end],ids[start+1:end+1]
