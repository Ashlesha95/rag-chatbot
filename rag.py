import os
import re
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings.fastembed import FastEmbedEmbeddings
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough
from langchain_groq import ChatGroq
from dotenv import load_dotenv

def get_embeddings():
    return FastEmbedEmbeddings(
        model_name="BAAI/bge-small-en-v1.5"
    )

def get_llm():
    load_dotenv()
    return ChatGroq(
        model="llama-3.3-70b-versatile",
        api_key=os.getenv("GROQ_API_KEY")
    )

def load_qa_chain(vectorstore_dir: str):
    embeddings = get_embeddings()
    vectorstore = Chroma(
        persist_directory=vectorstore_dir,
        embedding_function=embeddings
    )
    retriever = vectorstore.as_retriever(
        search_kwargs={"k": 10}
    )
    llm = get_llm()
    prompt = ChatPromptTemplate.from_template(
        "You are a helpful assistant that answers questions based on the provided context.\n"
        "If asked about topics, chapters, or contents, look for table of contents or headings.\n"
        "If the answer is not in the context, say 'I don't have that information in the uploaded documents.'\n\n"
        "Context: {context}\n\n"
        "Question: {question}\n\n"
        "Answer:"
    )
    def format_docs(docs):
        return "\n\n".join(doc.page_content for doc in docs)
    chain = (
            {"context": retriever | format_docs, "question": RunnablePassthrough()}
            | prompt
            | llm
            | StrOutputParser()
    )
    return chain


def answer_from_chapter(vectorstore_dir: str, chapter: str, question: str) -> str:
    embeddings = get_embeddings()
    vectorstore = Chroma(
        persist_directory=vectorstore_dir,
        embedding_function=embeddings
    )
    llm = get_llm()

    # get ALL chunks from this chapter using metadata filter
    results = vectorstore.get(
        where={"chapter": chapter}
    )

    if not results or not results["documents"]:
        return f"I couldn't find any content tagged as {chapter}. The chapter detection may have missed it during indexing."

    all_chunks = results["documents"]
    print(f"Found {len(all_chunks)} chunks for {chapter}")

    # check if summary or specific question
    summary_keywords = ["summary", "summarize", "what happens",
                        "describe", "tell me about", "overview"]
    is_summary = any(kw in question.lower() for kw in summary_keywords)

    if is_summary:
        # map-reduce: summarize in batches then combine
        batch_size = 10
        mini_summaries = []
        for i in range(0, len(all_chunks), batch_size):
            batch = all_chunks[i:i + batch_size]
            batch_text = "\n\n".join(batch)
            mini_prompt = f"""Summarize the following text from {chapter}.
Focus on key events, characters, and important details.

Text:
{batch_text}

Summary:"""
            mini_summary = llm.invoke(mini_prompt).content
            mini_summaries.append(mini_summary)

        combined = "\n\n".join(mini_summaries)
        final_prompt = f"""Combine these summaries from {chapter} into one coherent summary.
Include all important events, character developments, and key themes.

{combined}

Final summary:"""
        return llm.invoke(final_prompt).content

    else:
        # specific question — semantic search within this chapter only
        try:
            retriever = vectorstore.as_retriever(
                search_kwargs={
                    "k": 10,
                    "filter": {"chapter": chapter}
                }
            )
            prompt_template = ChatPromptTemplate.from_template(
                f"You are answering a question specifically about {chapter} of a book.\n"
                "Use ONLY the context below to answer. Be specific and detailed.\n"
                "If the answer is not in the context say so.\n\n"
                "Context: {context}\n\n"
                "Question: {question}\n\n"
                "Answer:"
            )
            def format_docs(docs):
                return "\n\n".join(doc.page_content for doc in docs)
            chain = (
                    {"context": retriever | format_docs,
                     "question": RunnablePassthrough()}
                    | prompt_template
                    | llm
                    | StrOutputParser()
            )
            return chain.invoke(question)
        except Exception as e:
            # fallback if filter fails
            chunks_text = "\n\n".join(all_chunks[:10])
            fallback_prompt = f"""Answer this question about {chapter} using the context below.
                          Context: {chunks_text}
                          Question: {question}
                          Answer:"""
            return llm.invoke(fallback_prompt).content

def smart_answer(vectorstore_path: str, question: str, chat_history: list = []) -> str:
    llm = get_llm()
    embeddings = get_embeddings()
    vectorstore = Chroma(
        persist_directory=vectorstore_path,
        embedding_function=embeddings
    )

    # build conversation history
    history_text = ""
    if chat_history:
        recent = chat_history[-8:]
        for msg in recent:
            role = "User" if msg["role"] == "user" else "Assistant"
            history_text += f"{role}: {msg['content']}\n"

    # step 1 — ask LLM what it needs to answer this question
    planning_prompt = f"""You are a helpful assistant answering questions about a book.

Conversation so far:
{history_text if history_text else "No previous conversation."}

User just asked: "{question}"

To answer this well, what specific information do you need from the book?
Write 2-3 search queries that would find the relevant parts.
Write ONLY the queries, one per line, nothing else."""

    search_queries_response = llm.invoke(planning_prompt).content
    search_queries = [
        q.strip() for q in search_queries_response.strip().split("\n")
        if q.strip()
    ][:3]

    print(f"Search queries: {search_queries}")

    # step 2 — search for relevant chunks using all queries
    all_chunks = []
    seen = set()
    for query in search_queries:
        try:
            docs = vectorstore.similarity_search(query, k=6)
            for doc in docs:
                if doc.page_content not in seen:
                    seen.add(doc.page_content)
                    chapter = doc.metadata.get("chapter", "Unknown")
                    all_chunks.append(f"[{chapter}]\n{doc.page_content}")
        except Exception as e:
            print(f"Search error: {e}")

    context = "\n\n---\n\n".join(all_chunks) if all_chunks else "No relevant content found."

    # step 3 — answer naturally using context + history
    answer_prompt = f"""You are a helpful, conversational assistant helping someone understand a book.
Use the conversation history and book context to give a natural, helpful answer.
If the question is vague, use the conversation history to understand what they mean.
Be conversational — don't say "based on the context" or "the document says".
Just answer naturally like you know the book well.
If you genuinely don't have enough information, say so honestly.

Conversation history:
{history_text if history_text else "No previous conversation."}

Relevant book content:
{context}

User: {question}

Answer:"""

    return llm.invoke(answer_prompt).content