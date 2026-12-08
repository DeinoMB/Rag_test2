# =============================================================
#  rag_test4.py  -  GitHub 에 올려서 Streamlit Cloud 로 배포하는 파일
#  (PDF 493~499페이지 rag_test4.py + 376~378페이지 단기 기억 + 엑셀 읽기)
#  제미나이 X  →  내 PC 의 Llama3 를 ngrok 주소로 불러서 씀
# =============================================================
import os

import pandas as pd
import streamlit as st
import tiktoken
from loguru import logger

from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder

# ---- 단기 기억(대화 기억)용 : 376페이지 ----
from langchain_community.chat_message_histories import ChatMessageHistory
from langchain_core.chat_history import BaseChatMessageHistory
from langchain_core.runnables.history import RunnableWithMessageHistory

from langchain_community.document_loaders import PyPDFLoader, Docx2txtLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

# ---- 원격(내 PC)에 있는 LLM 을 부르는 모듈 : 493페이지 19라인 ----
from langserve import RemoteRunnable

# ★★★ 여기만 꼭 바꾸기 ★★★  ngrok 에서 받은 내 도메인 + /llm/
SERVER_URL = "https://crease-recipient-unblock.ngrok-free.dev/llm/"

# 나와 가족 정보가 들어있는 엑셀 파일 (GitHub 에 같이 올림)
EXCEL_FILE = "my_info.xlsx"


# -------------------------------------------------------------
#  문서 처리 함수들 (rag_test3/4 와 동일 + 엑셀 추가)
# -------------------------------------------------------------
def tiktoken_len(text):
    tokenizer = tiktoken.get_encoding("cl100k_base")
    tokens = tokenizer.encode(text)
    return len(tokens)


def excel_to_documents(file_path_or_buffer, source_name):
    """엑셀의 한 줄(행) = 문서 하나 로 바꿔줌"""
    df = pd.read_excel(file_path_or_buffer)
    docs = []
    for i, row in df.iterrows():
        text = "\n".join(f"{col}: {row[col]}" for col in df.columns if pd.notna(row[col]))
        docs.append(Document(page_content=text, metadata={"source": f"{source_name} ({i + 2}행)"}))
    return docs


def get_text(docs):
    doc_list = []
    for doc in docs:
        file_name = doc.name
        with open(file_name, "wb") as file:
            file.write(doc.getvalue())
            logger.info(f"Uploaded {file_name}")
        if file_name.endswith(".pdf"):
            documents = PyPDFLoader(file_name).load_and_split()
        elif file_name.endswith(".docx"):
            documents = Docx2txtLoader(file_name).load_and_split()
        elif file_name.endswith(".xlsx"):
            documents = excel_to_documents(file_name, file_name)
        else:
            continue
        doc_list.extend(documents)
    return doc_list


def get_text_chunks(text):
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=900,
        chunk_overlap=100,
        length_function=tiktoken_len,
    )
    return text_splitter.split_documents(text)


@st.cache_resource  # 임베딩 모델은 무거우니까 한 번만 불러옴
def get_embeddings():
    return HuggingFaceEmbeddings(
        model_name="jhgan/ko-sroberta-multitask",
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )


def get_vectorstore(text_chunks):
    return FAISS.from_documents(text_chunks, get_embeddings())


def make_retriever(documents):
    chunks = get_text_chunks(documents)
    vectorstore = get_vectorstore(chunks)
    return vectorstore.as_retriever(search_type="mmr", search_kwargs={"k": 4})


def format_docs(docs):
    # 검색한 문서 결과를 하나의 문단으로 합쳐줌 (497페이지 116라인)
    return "\n\n".join(doc.page_content for doc in docs)


# -------------------------------------------------------------
#  단기 기억 : 세션별 대화 기록 저장소에서 꺼내기 (377페이지)
# -------------------------------------------------------------
def get_session_history(session_ids: str) -> BaseChatMessageHistory:
    if session_ids not in st.session_state["store"]:
        st.session_state["store"][session_ids] = ChatMessageHistory()
    return st.session_state["store"][session_ids]


FOLLOWUP_WORDS = ["위 답", "위의 답", "위에 답", "방금", "직전", "이전 답", "앞의 답", "앞에 답", "그 답",
                  "그거", "다시 말", "번역", "영어로", "요약"]


def is_followup(question):
    """'위 답변을 영어로' 처럼 이전 대답을 가리키는 질문인지 확인"""
    return any(word in question for word in FOLLOWUP_WORDS)


def get_chain_with_memory(llm):
    prompt = ChatPromptTemplate.from_messages(
        [
            ("system",
             "당신은 사용자의 개인 비서 AI 입니다. "
             "질문에 나오는 '나', '내', '우리'는 사용자 본인을 뜻합니다. "
             "아래 검색된 문맥(Context)을 사용하여 질문에 맞는 답변을 한국어로 30단어 이내로 하세요. "
             "답을 모른다면 모른다고 답변하세요.\n"
             "사용자가 '위 답변', '방금 대답', '그거'처럼 말하면 그것은 아래 [직전 답변] 하나만을 뜻합니다. "
             "그때는 [직전 답변]만 처리하고 다른 내용은 절대 덧붙이지 마세요.\n\n"
             "[직전 답변]\n{last_answer}\n\n"
             "Context:\n{context}"),
            MessagesPlaceholder(variable_name="history"),  # ← 이전 대화가 여기 들어감
            ("user", "{question}"),
        ]
    )
    chain = prompt | llm | StrOutputParser()
    return RunnableWithMessageHistory(
        chain,
        get_session_history,
        input_messages_key="question",
        history_messages_key="history",
    )


# -------------------------------------------------------------
#  화면
# -------------------------------------------------------------
def main():
    st.set_page_config(page_title="Streamlit_remote_RAG", page_icon=":books:")
    st.title("_RAG_test4 :red[Q/A Chat]_ :books:")

    if "messages" not in st.session_state:
        st.session_state["messages"] = [{"role": "assistant",
                                         "content": "안녕하세요! 저에 대해, 그리고 가족에 대해 궁금한 걸 물어보세요!"}]
    if "store" not in st.session_state:  # 대화 기록(기억) 저장소
        st.session_state["store"] = dict()

    # 처음 켤 때 my_info.xlsx 를 자동으로 읽어서 검색기 만들기
    if "retriever" not in st.session_state:
        st.session_state.retriever = None
        if os.path.exists(EXCEL_FILE):
            with st.spinner("내 정보 엑셀을 읽는 중..."):
                st.session_state.retriever = make_retriever(excel_to_documents(EXCEL_FILE, EXCEL_FILE))

    # 사이드바 : 파일 추가로 올리기 (463페이지 그림과 같은 모양)
    with st.sidebar:
        uploaded_files = st.file_uploader("Upload your file", type=["pdf", "docx", "xlsx"],
                                          accept_multiple_files=True)
        process = st.button("Process")
        st.caption(f"기본 데이터: {EXCEL_FILE}")

    if process and uploaded_files:
        with st.spinner("문서를 읽는 중..."):
            documents = get_text(uploaded_files)
            if os.path.exists(EXCEL_FILE):
                documents += excel_to_documents(EXCEL_FILE, EXCEL_FILE)
            st.session_state.retriever = make_retriever(documents)
        st.success("문서 준비 완료!")

    # 이전 대화 화면에 다시 그리기
    for msg in st.session_state.messages:
        st.chat_message(msg["role"]).write(msg["content"])

    if user_input := st.chat_input("메세지를 입력해 주세요"):
        st.session_state.messages.append({"role": "user", "content": user_input})
        st.chat_message("user").write(user_input)

        with st.chat_message("assistant"):
            # 내 PC 의 Llama3 를 원격으로 불러옴 (498페이지 134라인)
            llm = RemoteRunnable(SERVER_URL, headers={"ngrok-skip-browser-warning": "true"})
            chat_container = st.empty()

            # 0) 기억(History)에서 바로 직전 AI 답변 꺼내기
            history = get_session_history("abc123")
            last_answer = next((m.content for m in reversed(history.messages) if m.type == "ai"), "")

            # 1) 엑셀/문서에서 질문과 관련된 내용 찾기 (RAG)
            #    "위 답변을 영어로" 처럼 이전 대답을 가리키는 질문이면 검색하지 않고 기억만 사용
            source_documents = []
            if is_followup(user_input) and last_answer:
                context = "(이번 질문은 문서 검색 없이 [직전 답변]만 사용하세요)"
            else:
                if st.session_state.retriever is not None:
                    source_documents = st.session_state.retriever.invoke(user_input)
                context = format_docs(source_documents) if source_documents else "(검색된 문서 없음)"

            # 2) 기억이 붙은 체인으로 답변 스트리밍
            chain_with_memory = get_chain_with_memory(llm)
            answer = ""
            for attempt in range(3):  # 빈 대답이 오면 최대 3번까지 다시 물어봄
                chunks = []
                try:
                    for chunk in chain_with_memory.stream(
                        {"question": user_input, "context": context, "last_answer": last_answer or "(없음)"},
                        config={"configurable": {"session_id": "abc123"}},
                    ):
                        chunks.append(chunk)
                        chat_container.markdown("".join(chunks).strip() or "...")
                except Exception as e:
                    st.error(f"내 PC 서버에 연결하지 못했어요. server.py 와 ngrok 이 켜져 있는지 확인하세요.\n\n{e}")
                    st.stop()
                answer = "".join(chunks).strip()
                if answer:
                    break
                # 빈 대답이면 방금 기억에 저장된 (질문, 빈 대답) 2개를 지우고 다시 시도
                history = get_session_history("abc123")
                history.messages = history.messages[:-2]
            if not answer:
                answer = "죄송해요, 대답을 만들지 못했어요. 다시 한 번 물어봐 주세요."
                chat_container.markdown(answer)

            # 3) 참고 문서 확인 패널
            if source_documents:
                with st.expander("참고 문서 확인"):
                    for doc in source_documents:
                        st.markdown(doc.metadata["source"], help=doc.page_content)

        st.session_state.messages.append({"role": "assistant", "content": answer})
        # 기억이 너무 길어지면 모델이 헷갈리므로 최근 5번의 대화(10개 메시지)만 남김
        history = get_session_history("abc123")
        history.messages = history.messages[-10:]



if __name__ == "__main__":
    main()
