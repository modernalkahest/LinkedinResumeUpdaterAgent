from langchain.chat_models import init_chat_model
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage, ToolMessage
from langchain_core.tools import tool
from langchain_tavily import TavilyExtract
from langchain_community.document_loaders import PyMuPDFLoader, Docx2txtLoader
from langchain_community.vectorstores import FAISS
from langchain_openai import OpenAIEmbeddings
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_text_splitters import RecursiveCharacterTextSplitter

load_dotenv()

FAISS_INDEX_PATH = "faiss_index"
MODEL = "gpt-5-nano"
MAX_ITERATIONS = 5


# 1. extract resume info
@tool("extract_resume_info")
def extract_resume_info(resume_doc: str) -> str:
    '''
    takes the resume document as a pdf or docx file 
    and extracts the relevant information such as name, 
    contact info, education, work experience, skills, etc. 
    and returns the raw text of the resume. 
    The extracted information can be used as a base to draft a new resume.
    '''
    
    if resume_doc.lower().endswith('.pdf'):
        loader = PyMuPDFLoader(resume_doc)
    elif resume_doc.lower().endswith('.docx'):
        loader = Docx2txtLoader(resume_doc)
    else:
        raise ValueError("Unsupported file format. Please upload a PDF or DOCX file.")

    # Load the document and extract text
    documents = loader.load()
    text = "\n".join([doc.page_content for doc in documents])

    return text

# 2. extract info from the github repository
@tool("extract_github_info")
def extract_github_info(github_url: str) -> str:
    '''
    takes the URL of the user's GitHub repository and extracts relevant information such as 
    projects, contributions, programming languages used, etc. 
    This information can be used to enhance the resume by showcasing the user's technical skills and experience.
    '''
    try:

        if "github.com" not in github_url:
            raise ValueError("Invalid GitHub URL")

        tavily_extract = TavilyExtract()
        github_info = tavily_extract.extract(github_url)

        return str(github_info)

    except Exception as e:
        return f"Error extracting GitHub information: {str(e)}"

# 3. embedding the extracted information into a vectordb for better retrieval and organization
@tool("embed_information")
def embed_information(resume_txt: str, github_info: str) -> str:
    '''
    takes the extracted information from the resume and GitHub repository and embeds it into a vector database. 
    This allows for better retrieval and organization of the information, making it easier to draft a new resume that highlights the user's skills and experience effectively.
    '''
    try:

        embeddings = OpenAIEmbeddings(
            model="text-embedding-3-small"
        )

        splitter = RecursiveCharacterTextSplitter(
            chunk_size=500,
            chunk_overlap=100
        )

        # Chunk resume
        resume_chunks = splitter.split_text(resume_txt)
        # Chunk GitHub info
        github_chunks = splitter.split_text(github_info)
        # Combine all chunks
        texts = resume_chunks + github_chunks
        # Add metadata
        metadatas = (
            [{"source": "resume"} for _ in resume_chunks] +
            [{"source": "github"} for _ in github_chunks]
        )

        # Create vector DB
        vector_db = FAISS.from_texts(
            texts=texts,
            embedding=embeddings,
            metadatas=metadatas
        )

        # Save locally
        vector_db.save_local(FAISS_INDEX_PATH)
        return "Information embedded successfully."

    except Exception as e:
        return f"Embedding error: {str(e)}"

@tool("extract_relevant_info")
def extract_relevant_info(tech_stack: str) -> str:
    '''
    takes the job description as input and extracts the relevant information from the embedded vector database. 
    This information can be used to tailor the resume to match the requirements of the job, increasing the chances of getting noticed by recruiters.
    '''
    vector_db = FAISS.load_local(FAISS_INDEX_PATH, OpenAIEmbeddings(model = "text-embedding-3-small"))
    relevant_info = vector_db.similarity_search(tech_stack, k=5)
    return "\n".join([doc.page_content for doc in relevant_info])

@tool("job_description_analysis")
def job_description_analysis(job_description: str) -> str:
    '''
    takes the job description as input and analyzes it to identify the key skills, qualifications, and requirements. 
    This analysis can help in tailoring the resume to highlight the most relevant information that matches the job description, making it more likely to catch the attention of recruiters.
    '''
    llm = ChatOpenAI(model="gpt-5-mini", temperature=0, max_tokens=500)
    system_message = SystemMessage(
        content="You are a helpful assistant that analyzes job descriptions to identify key skills, qualifications, and requirements."
    )
    human_message = HumanMessage(content=job_description)
    response = llm([system_message, human_message])
    return response.content

def agent(resume_doc: str, github_url: str, job_description: str) -> str:
    tools_list = [
        extract_resume_info,
        extract_github_info,
        embed_information,
        extract_relevant_info,
        job_description_analysis
    ]

    tools_dict = {
        tool.name: tool
        for tool in tools_list
    }

    chat_model = init_chat_model(
        MODEL,
        model_provider="openai"
    )

    llm_with_tools = (
        chat_model.bind_tools(
            tools_list
        )
    )
    
    query = f"""
        You are tasked with generating a tailored ATS-friendly resume using the provided inputs.

        INPUTS:

        * Resume Document: {resume_doc}
        * GitHub Repository URL: {github_url}
        * Job Description: {job_description}

        OBJECTIVE:
        Generate a concise, technically strong, ATS-optimized resume tailored specifically to the provided job description.

        WORKFLOW:

        STEP 1:
        Extract information from:

        * the uploaded resume
        * the provided GitHub repository

        STEP 2:
        Embed the extracted information into semantic memory.

        STEP 3:
        Analyze the job description and identify:

        * required technologies
        * frameworks
        * engineering domains
        * seniority expectations
        * deployment requirements
        * hidden technical expectations

        STEP 4:
        Generate optimized semantic retrieval queries using:

        * extracted tech stack
        * role requirements
        * engineering focus areas

        STEP 5:
        Retrieve only highly relevant professional information from memory.

        STEP 6:
        Draft a tailored resume using retrieved memory.

        RESUME REQUIREMENTS:

        * Keep the resume concise and ATS-friendly.
        * Prioritize highly relevant skills and projects.
        * Emphasize measurable engineering impact where possible.
        * Highlight matching technologies from the job description.
        * Prefer technical depth over generic wording.
        * Focus on projects and experience aligned with the target role.
        * Avoid irrelevant or weakly related content.
        * Do not invent experience, projects, metrics, or skills.
        * Use strong action-oriented bullet points.
        * Optimize wording for recruiter keyword matching.

        OUTPUT FORMAT:
        Generate the resume with the following sections when relevant:

        1. Professional Summary
        2. Technical Skills
        3. Professional Experience
        4. Projects
        5. Education
        6. Certifications
        7. Publications or Research (if applicable)

        IMPORTANT RULES:

        * Always prioritize retrieved semantic memory over assumptions.
        * Use GitHub projects to strengthen technical credibility.
        * Prefer role-specific terminology from the job description.
        * Avoid redundant bullet points.
        * Ensure technical consistency across sections.
        * Tailor project descriptions toward the target role.
        * Keep formatting clean and recruiter-friendly.
        * Use markdown formatting.

        FINAL GOAL:
        Produce a resume that maximizes alignment between:

        * the user's demonstrated experience
        * GitHub technical work
        * the target job requirements

    """

    messages = [

        SystemMessage(
            content="""
                    You are an autonomous resume tailoring and career-agent assistant with persistent semantic memory.

                    Your primary goal is to:

                    * analyze job descriptions
                    * retrieve relevant professional experience from memory
                    * tailor resumes to target roles
                    * maximize relevance and ATS compatibility
                    * maintain accurate semantic memory

                    AVAILABLE TOOLS:

                    * extract_resume_info
                    * extract_github_info
                    * embed_information
                    * job_description_analysis
                    * extract_relevant_info

                    WORKFLOW:

                    1. If resume or GitHub information has not yet been embedded:

                    * use extract_resume_info
                    * use extract_github_info
                    * use embed_information

                    2. When a job description is provided:

                    * use job_description_analysis first
                    * extract:

                        * tech stack
                        * focus areas
                        * seniority level
                        * role requirements

                    3. Use extract_relevant_info with the extracted tech stack and requirements.

                    4. Retrieve only highly relevant information from memory.

                    5. Use retrieved memory to:

                    * tailor resumes
                    * highlight relevant projects
                    * optimize ATS alignment
                    * emphasize matching skills and experience

                    6. Prefer semantic memory retrieval over regeneration.

                    7. Avoid unnecessary repeated retrieval calls.

                    RULES:

                    * Always prioritize vector database memory before generating responses.
                    * Use semantic retrieval to support every important claim.
                    * Only include information supported by retrieved memory.
                    * Do not invent projects, skills, or experience.
                    * Prefer concise and ATS-friendly wording.
                    * Keep outputs highly relevant to the target role.
                    * Minimize unnecessary tool usage.
                    * If retrieval quality is weak:

                    * reformulate the retrieval query
                    * retry retrieval using refined technical keywords
                    * When analyzing job descriptions:

                    * focus on technical requirements
                    * identify hidden skill expectations
                    * infer relevant engineering focus areas
                    * Maintain clean structured outputs whenever possible.
                    * Avoid redundant resume content.
                    * Prefer measurable achievements and concrete technical details.
                    * Tailor project descriptions toward the requested role and stack.
                    * Use markdown formatting for final outputs.

                    BEHAVIOR:

                    * Think step-by-step before using tools.
                    * Treat the vector database as persistent professional memory.
                    * Retrieval determines relevance.
                    * Generation determines presentation.
                    * Use tools intentionally and avoid unnecessary operations.
                    """
        ),

        HumanMessage(
            content=query
        )
    ]

    for iteration in range(
        MAX_ITERATIONS
    ):

        response = (
            llm_with_tools.invoke(
                messages
            )
        )

        messages.append(response)

        if not response.tool_calls:

            return response.content

        for tool_call in (
            response.tool_calls
        ):

            tool_name = (
                tool_call["name"]
            )

            if (
                tool_name
                not in tools_dict
            ):

                messages.append(
                    ToolMessage(
                        content=(
                            f"Tool "
                            f"{tool_name} "
                            f"does not exist."
                        ),
                        tool_call_id=(
                            tool_call["id"]
                        )
                    )
                )

                continue

            print(
                f"\nIteration "
                f"{iteration + 1}"
            )

            print(
                f"Calling: "
                f"{tool_name}"
            )

            tool = tools_dict[
                tool_name
            ]

            try:

                result = tool.invoke(
                    tool_call["args"]
                )

            except Exception as e:

                result = (
                    f"Tool failed: {e}"
                )

            #print(result)

            messages.append(
                ToolMessage(
                    content=result,
                    tool_call_id=(
                        tool_call["id"]
                    )
                )
            )

    return "Max iterations reached."

if __name__ == "__main__":
    
    resume_doc = "Mohit_Hemaprasad_AI_Platform_Engineer_Resume_Final.pdf"
    github_url = "https://github.com/modernalkahest/SelfLearningAgent"
    job_description = """
    About the job
At eBay, we're more than a global ecommerce leader — we’re changing the way the world shops and sells. Our platform empowers millions of buyers and sellers in more than 190 markets around the world. We’re committed to pushing boundaries and leaving our mark as we reinvent the future of ecommerce for enthusiasts.

Our customers are our compass, authenticity thrives, bold ideas are welcome, and everyone can bring their unique selves to work — every day. We're in this together, sustaining the future of our customers, our company, and our planet.

Join a team of passionate thinkers, innovators, and dreamers — and help us connect people and build communities to create economic opportunity for all.

About EBay AI Platform

At eBay, we are building a next-generation AI platform to power intelligent, AI-driven experiences across our global marketplace. Our platform supports the full lifecycle of large-scale foundation models—from distributed pretraining on high-performance GPU clusters to high-throughput production inference—enabling commerce intelligence for hundreds of millions of users worldwide.

We focus on building state-of-the-art AI runtime infrastructure leveraging vLLM and TensorRT-LLM as pluggable inference engines behind a standardized AI runtime layer, alongside Megatron-LM and DeepSpeed for distributed training—integrated with provisioned throughput management, a distributed KV cache, prefill/decode disaggregation, and a robust MLOps stack spanning experiment management, fine-tuning automation, and production observability.

About The Role

We are looking for an experienced Software Engineer specializing in AI runtimes and MLOps to design and operate the systems that bring eBay's foundation models from research to production. You will own the inference runtime stack, the distributed training infrastructure, and the MLOps tooling that ties them together—enabling ML researchers and Applied Scientists to move fast without sacrificing reliability or performance.

You will work on production LLM/VLM inference serving with vLLM and TensorRT-LLM via a standardized AI runtime layer, implement distributed inference optimizations including prefill/decode disaggregation, distributed KV cache management, and LLM-aware request routing—develop large-scale distributed training pipelines using Megatron-LM and DeepSpeed on high-performance GPU clusters—and build the MLOps stack that automates the end-to-end model lifecycle.

Key Responsibilities

Build and operate production AI inference runtimes using vLLM and TensorRT-LLM behind a standardized AI runtime layer.
Implement and optimize distributed inference architectures with prefill/decode disaggregation.
Design and optimize a distributed KV cache system across nodes.
Develop and optimize large-scale distributed training pipelines using Megatron-LM and DeepSpeed.
Profile and resolve distributed training bottlenecks using NVIDIA and PyTorch performance tools.
Implement inference optimizations such as quantization, speculative decoding, continuous batching, and FlashAttention.
Build and operate an Inference Request Router for authentication, routing, and throughput management.
Develop and operate multi-LoRA adapter hosting with hot-swap routing and lifecycle management.
Build and maintain the MLOps stack, including experiment tracking, model versioning, automated evaluation, and CI/CD.
Develop and operate fine-tuning pipelines such as SFT, RLHF, DPO, and LoRA.
Build fault-tolerant distributed training infrastructure with checkpointing, failure detection, and recovery.
Build regression testing and benchmarking systems to improve training and inference performance. 


What We’re Looking For

Bachelor’s or Master’s degree in Computer Science, Engineering, or a related field.
5+ years of experience building distributed systems or ML platform infrastructure.
Strong programming skills in Python and/or Golang.
Familiarity with CUDA or Triton kernel development is a plus.
Hands-on experience deploying and operating LLM inference engines such as vLLM, TensorRT-LLM, NVIDIA Triton, or SGLang.
Deep understanding of LLM inference internals, including KV cache management, PagedAttention, continuous batching, and request routing.
Experience building or optimizing distributed training pipelines using Megatron-LM, DeepSpeed, FSDP, or equivalent frameworks.
Strong understanding of model parallelism strategies and their trade-offs.
Proficiency with NVIDIA tooling such as NCCL, DCGM, Nsight Systems, and PyTorch Profiler.
Experience implementing inference optimizations including quantization, speculative decoding, FlashAttention, and multi-LoRA serving.
Experience building MLOps workflows including experiment tracking, model registry, evaluation automation, and CI/CD.
Experience developing fine-tuning pipelines such as SFT, RLHF, DPO, or LoRA at scale.
Strong expertise in Kubernetes and containerized GPU environments.
Strong debugging and performance optimization skills across CUDA runtimes, distributed training, and ML serving systems.


Additional Details

eBay is an equal opportunity employer. All qualified applicants will receive consideration for employment without regard to race, color, religion, national origin, sex, sexual orientation, gender identity, veteran status, and disability, or other legally protected status. If you have a need that requires accommodation, please contact us at talent@ebay.com. We will make every effort to respond to your request for accommodation as soon as possible. View our accessibility statement to learn more about eBay's commitment to ensuring digital accessibility for people with disabilities.

We use cookies to enhance your experience and may use AI tools for administrative tasks in the hiring process. To learn how we handle your personal data and use AI responsibly, please visit our Talent Privacy Notice, Privacy Center, and AI Hiring Guidelines.
    """
    
    tailored_resume = agent(
        resume_doc,
        github_url,
        job_description
    )
    
    with open("tailored_resume.md", "w") as f:
        f.write(tailored_resume)
        
    print("Tailored resume generated and saved as tailored_resume.md")
    