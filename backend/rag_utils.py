
from langchain_openai import ChatOpenAI
import os
import re

# Property rows look like "Property: ASH-DEN Union, Denver CO; ..." or "Property: ASH-DEN Union; ..."
PROPERTY_ROW = re.compile(r"Property:\s*(ASH-[A-Z]{3})\s+([A-Za-z]+)(?:,\s*([A-Za-z .]+?)\s+[A-Z]{2})?;")
PROPERTY_CODE = re.compile(r"\bASH-[A-Z]{3}\b")
MAX_CHUNKS_PER_PROPERTY = 2
_alias_cache = {}


def property_aliases(vectorstore) -> dict:
    """Map each property code to the words a guest may use for it (code, property name, city),
    read from the property-matrix rows of the indexed chunks."""
    key = id(vectorstore)
    if key not in _alias_cache:
        aliases = {}
        for doc in vectorstore.docstore._dict.values():
            for code, name, city in PROPERTY_ROW.findall(doc.page_content):
                words = aliases.setdefault(code, {code.lower()})
                words.add(name.lower())
                if city:
                    words.add(city.strip().lower())
        _alias_cache[key] = aliases
    return _alias_cache[key]


def properties_in_query(query: str, vectorstore) -> list[str]:
    """Property codes the query refers to, by code, property name or city."""
    q = query.lower()
    return [
        code for code, words in property_aliases(vectorstore).items()
        if any(re.search(r"\b" + re.escape(w) + r"\b", q) for w in words)
    ]


# Retrieve the top-k relevant chunks from the vector store
def retrieve(query: str, k: int = 2, vectorstore=None) -> list[str]:
    targets = properties_in_query(query, vectorstore)

    if not targets:
        # Group-wide question: plain semantic similarity search
        results = vectorstore.similarity_search(query, k=k)
    else:
        # Property-aware re-ranking. The property-matrix rows differ only by the property
        # name, which the embedding barely separates, so a question about ASH-DEN can rank
        # ASH-ATL rows first. Rank every chunk semantically, then:
        ranked = vectorstore.similarity_search(query, k=vectorstore.index.ntotal)
        codes = [set(PROPERTY_CODE.findall(d.page_content)) for d in ranked]
        selected = []
        # 1) take the best chunks about each property named in the question
        for target in targets:
            about_target = [i for i, c in enumerate(codes) if target in c and i not in selected]
            selected += about_target[:MAX_CHUNKS_PER_PROPERTY]
        # 2) fill with the best remaining chunks, skipping rows about other properties only
        for i, c in enumerate(codes):
            if len(selected) >= k:
                break
            if i in selected or (c and not c & set(targets)):
                continue
            selected.append(i)
        results = [ranked[i] for i in selected[:k]]

    # Return each chunk with its content and metadata
    return [
        f"Content:\n{r.page_content}\n\nMetadata:\n{r.metadata}"
        for r in results
    ]

# Define the generation function that prompts the LLM with retrieved context
def generate(query, retrieved_chunks,model) -> str:

    prompt = f"""
    You are an AI assistant answering questions about hotel policies.

    User Query:
    {query}

    Retrieved Policy Information:
    {retrieved_chunks}

    Rules:
    1. Use ONLY facts stated in the Retrieved Policy Information. Do not use outside knowledge,
       general hotel-industry practice, or assumptions.
    2. Answer the exact question first, in 2 to 5 short sentences (or a short bullet list for
       multi-part questions). Do not add information the question did not ask about.
    3. Keep the conditions, limits, and exceptions that change the answer, such as "subject to
       availability", fee caps, pet limits, taxes, manager approval, or "unless the confirmation
       states otherwise".
    4. Property-specific values (parking, pet fees, breakfast, check-in/check-out times) apply only
       to the property they are listed for. Quote the property code and the exact amount or time.
       Never transfer a value from one property to another and never calculate or estimate an
       amount that is not stated.
    5. If the question names a property that is not in the retrieved information, say that the
       documents do not contain details for that property and that the live property profile or
       the property team must be checked. Do not guess.
    6. Do not promise refunds, fee waivers, upgrades, or exceptions. Explain who can approve them
       and under which documented conditions.
    7. If the retrieved passages conflict, point out the conflict instead of choosing one silently.
    8. If the information is insufficient, reply: "The available policy documents do not contain
       enough information to answer this question. Please escalate to the property team."
       If only part of the question is covered, answer that part and state which part is not covered.
    9. Finish with one line: "Source: <name of the policy document(s) used>".

    Answer:
    """

    return model.invoke(prompt)

# Define the full RAG pipeline combining retrieval and generation
def rag(
    query: str,
    k: int = 2,
    model_name: str = "gpt-4o-mini",
    temperature: float = 0.0,
    top_p: float = 1.0,
    max_tokens: int = 512,
    vectorstore=None
):
    # Create the generator model
    model = ChatOpenAI(
        model=model_name,
        temperature=temperature,
        top_p=top_p,
        max_tokens=max_tokens,
        openai_api_key=os.getenv('OPENAI_API_KEY'),
        openai_api_base=os.getenv('OPENAI_API_BASE')
    )

    # Retrieve relevant chunks
    retrieved_chunks = retrieve(query=query, k=k,vectorstore=vectorstore)

    # Generate answer using retrieved chunks
    answer = generate(
        query=query,
        retrieved_chunks=retrieved_chunks,
        model=model
    )

    return answer.content, retrieved_chunks
