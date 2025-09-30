import pandas as pd
import openai
import numpy as np
import json
from sentence_transformers import SentenceTransformer
from transformers import pipeline

#df.sample(1)["provision"].iloc[0]
#sample_df=df.head(2000)
haystack_embeddings=df["embeddings"].tolist()
haystack=df["provision"].toList()
model =SentenceTransformer('all-MiniLM-L6-v2')


def get_embeddings(text,model):
    if isinstance(text,str):
        text=[text]
    embeddings=model.encode(text)
    return embeddings   

def get_similarity(a,b):
    return np.dot(a,b)/(np.linalg.norm(a)*np.linalg.norm(b))

def retrieve_supporting_provisions(question,haystack,haystack_embeddings,top_k=5):
    question_embedding=get_embeddings(question,model)
    similarities=[get_similarity(question_embedding[0],emb)for emb in haystack_embeddings]
    top_k_results=np.argsort(similarities)[::-1][:top_k]
    return [haystack[i] for i in top_k_results]

    
pipe = pipeline("text-generation", model="meta-llama/Llama-3.2-3B-Instruct",device=0,max_length=512)

def generate_answer(question,haystack,haystack_embeddings):
    supporting_provisions=retrieve_supporting_provisions(question,haystack,haystack_embeddings)

    system_prompt="You are a legal assistant"
    prompt="""Answer the following question base on the context.
    Context:
    {context}
    Question:
    {question}

    Answer in a clear and concise manner 
    """
    context="\n".join(supporting_provisions)
    query=prompt.format(context=context,question=question)

    messages = [
        {"role":"system","content":system_prompt},
        {"role": "user", "content": query},
    ]   
    response=pipe(messages)
    return response[0]["generated_text"][2]["content"],context

if __name__=="__main__":
    df = pd.read_parquet("hf://datasets/TheFuzzyScientist/ledgar_qa_retrieval/dataset.parquet")[["provision"]]
    df['embeddings']=list(get_embeddings(df['provision'].tolist(),model))



    question="What is the per share value of the preffered stock?"
    answer,context=generate_answer(question)
    print(answer)
    print(context)
