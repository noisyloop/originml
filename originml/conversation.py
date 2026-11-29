from .tokenizer import EOS

def build_context(store,tokenizer,session,prompt,token_budget,history_limit=10,memory_limit=5):
    if type(token_budget) is not int or token_budget<1:
        raise ValueError("Invalid token budget")
    # Preserve the newest user input first, then add whole optional sections.
    tail = "User: "+prompt+"\nAssistant:"
    ids = tokenizer.encode(tail,bos=True)
    if len(ids)>token_budget:
        return ids[-token_budget:]
    prefix = ""
    instructions = store.get_setting("custom_instructions")
    if instructions:
        section = "Instructions: "+instructions+"\n"
        if len(tokenizer.encode(section+tail,bos=True))<=token_budget:
            prefix = section
    sections = []
    identity = store.get_setting("identity")
    if identity:
        sections.append("Identity: "+identity+"\n")
    for memory in store.search(prompt,memory_limit):
        sections.append("Memory: "+memory["content"]+"\n")
    recent = []
    for message in reversed(store.history(session,history_limit)):
        recent.insert(0,message["role"].capitalize()+": "+message["content"]+"\n")
        candidate = prefix+"".join(recent)+tail
        if len(tokenizer.encode(candidate,bos=True))>token_budget:
            recent.pop(0)
            break
    body = "".join(recent)+tail
    for section in sections:
        candidate = prefix+section+body
        if len(tokenizer.encode(candidate,bos=True))<=token_budget:
            prefix += section
    return tokenizer.encode(prefix+body,bos=True)

class Conversation:
    def __init__(self,model,tokenizer,store,session="default"):
        if model.vocab_size!=tokenizer.vocab_size:
            raise ValueError("Vocabulary mismatch")
        self.model,self.tokenizer,self.store,self.session = model,tokenizer,store,session

    def reply(self,prompt,max_new_tokens=30,**sampling):
        if not prompt.strip():
            raise ValueError("Empty prompt")
        ids = build_context(self.store,self.tokenizer,self.session,prompt,self.model.config.context_length)
        generated = self.model.generate(ids,max_new_tokens=max_new_tokens,**sampling)
        answer = self.tokenizer.decode(generated[len(ids):])
        self.store.append(self.session,"user",prompt)
        self.store.append(self.session,"assistant",answer)
        return answer
