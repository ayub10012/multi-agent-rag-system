from langchain_google_genai import ChatGoogleGenerativeAI

llm = ChatGoogleGenerativeAI(model="models/gemini-2.5-flash-lite")

# ---------------- Planner Agent ----------------
def planner_agent(user_query):
    prompt = f"""
You are a Planner Agent.
Break the user's task into clear steps.

User task:
{user_query}

Return only numbered steps.
"""
    return llm.invoke(prompt).content


# ---------------- Executor Agent ----------------
def executor_agent(plan, vector_db):
    retriever = vector_db.as_retriever(search_kwargs={"k": 5})
    docs = retriever.invoke(plan)

    context = "\n\n".join(
        [f"[{d.metadata.get('source', 'doc')}]\n{d.page_content}" for d in docs]
    )

    prompt = f"""
Use ONLY this context to execute the plan.

Plan:
{plan}

Context:
{context}

Provide a detailed answer with citations.
"""
    answer = llm.invoke(prompt).content

    return answer, docs, "Chroma Vector Search"


# ---------------- Validator Agent ----------------
def validator_agent(answer, docs):
    context = "\n".join([d.page_content for d in docs])

    prompt = f"""
You are a Validator Agent.

Context:
{context}

Answer:
{answer}

Is the answer grounded and correct?
Reply VALID or INVALID with reason.
"""
    return llm.invoke(prompt).content


# ---------------- Evaluation ----------------
def evaluate_answer(answer, docs):
    combined_context = " ".join([d.page_content.lower() for d in docs])
    answer_words = answer.lower().split()

    grounded_count = sum(1 for w in answer_words if w in combined_context)
    groundedness = round(grounded_count / max(len(answer_words), 1), 2)

    return {
        "Groundedness": groundedness,
        "Citations Present": "[" in answer
    }


# ---------------- Coordinator ----------------
def run_agentic_rag(query, vector_db, max_retries=2):
    memory = []
    plan = planner_agent(query)

    for attempt in range(max_retries + 1):
        answer, docs, tool = executor_agent(plan, vector_db)
        validation = validator_agent(answer, docs)
        metrics = evaluate_answer(answer, docs)

        memory.append({
            "Attempt": attempt + 1,
            "Plan": plan,
            "Tool": tool,
            "Validation": validation,
            "Metrics": metrics
        })

        if "VALID" in validation.upper():
            final_metrics = evaluate_answer(answer, docs)
            return answer, plan, validation, final_metrics, memory

        # Improve plan if validation fails
        plan = planner_agent(
            f"Previous plan failed. Improve it.\nUser task: {query}"
        )

    return "❌ Failed after retries", plan, validation, metrics, memory
