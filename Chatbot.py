from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.document_loaders import DirectoryLoader, UnstructuredFileLoader
from langchain_community.vectorstores import FAISS
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores.utils import DistanceStrategy
from langchain_core.prompts import ChatPromptTemplate
from langchain_ollama import ChatOllama
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough
loader = DirectoryLoader(               #đọc tất c file trong cùng thư mục
    path="./Paper",                     #đường dẫn là Paper tức là folder Paper
    glob="**/*.pdf",                    #đọc tất cả các file có định dạng pdf ("**/*.*" là đọc tất cả các file không kể định dạng)
    loader_cls=UnstructuredFileLoader,  # dùng công cụ nào để dọc từng file
    show_progress=True,                 #hiển thị tiến độ (0% 50% 100%) giúp biết chương trình có đang bị treo
    use_multithreading=True             #cho phép đọc nhiều file cùng lúc
)

docs = loader.load()

for doc in docs:
    print(doc.metadata["source"])
print(len(docs))

MARKDOWN_SEPARATORS = [
"\n#{1,6} ",               #Tiêu để Markdown: #, ##, ###
"```\n",                   #Khối code
"\n\\*\\*.+\\*\\*\n",      #Văn bản in dậm **text**
"\n---+\n",                #Đường kẻ ngang ---
"\n___+\n",                #Đường kẻ ngang ___
"\n\n",                    #Đoạn văn
"\n",                      #Dòng mới
" ",                       #Khoảng trắng
"",                        #Ký tự cuối cùng nếu không tách được
]
# LangChain sẽ làm như sau:
#
# Thử cắt ở Heading (#)
# Không được → thử code block
# Không được → thử đường kẻ ngang
# Không được → thử đoạn văn (\n\n)
# Không được → thử dòng (\n)
# Không được → thử khoảng trắng ( )
# Không được nữa → cắt theo ký tự
#
# Mục tiêu là giữ các ý liên quan nằm cùng một chunk.
# bạn nên hiểu separators như sau:
#
# Chúng là danh sách các vị trí mà LangChain ưu tiên cắt văn bản, từ mức có ý nghĩa nhất (heading, paragraph) tới mức kém ý nghĩa nhất (dấu cách, ký tự).
# Điều này giúp tạo ra các chunk giữ được ngữ cảnh tốt hơn cho bước embedding và retrieval.
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size = 1200,
    chunk_overlap = 200,
    add_start_index = True,  #lưu lại vị trí bắt đầu của chunk trong tài liệu gốc.
    strip_whitespace = True, #loại bọ khoảng trắng ở đầu và cuối chunk
    separators = MARKDOWN_SEPARATORS,
)
splits = text_splitter.split_documents(docs)
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)
vectorstore = FAISS.from_documents(
    documents = splits,
    embedding = embeddings,
    distance_strategy = DistanceStrategy.COSINE
)
retriever = vectorstore.as_retriever(
    search_type = "similarity_score_threshold",     #chỉ lấy lại chunk có điểm tương dồng >0.2 và lấy tối đa 5 chunk
    search_kwargs = {"k":5, "score_threshold":0.2}
)
template = (
    "You are a strict, citation-focused assistant for a private knowledge base. \n"
    "RULES:\n"
    "1) Use only the provided context to answer. \n"
    "2) If the answer is not clearly contained in the context, say: "
    "\"I don't know based on the provided documents.\"\n"
    "3) Do NOT use outside knowledge, guessing, or web  information.\n"
    "4) If applicable, cite sources as (source:page) using the metadata.\n\n"
    "Context:\n{context}\n\n"
    "Question: {question}"
)

prompt = ChatPromptTemplate.from_template(template)
llm = ChatOllama(
    model="llama3.2",
    temperature=0
)
rag_chain = (
            {"context":retriever, "question":RunnablePassthrough()}
            | prompt
            | llm
            | StrOutputParser()
)
question = input("Question: ")
answer = rag_chain.invoke(question)
print(answer)