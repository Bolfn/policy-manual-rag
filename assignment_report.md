# Assignment Report

## 1. Business Context

This project supports employees with a RAG-based tool that helps them find answers to questions about company policy. The web interface and natural question-answering workflow make the manual easier to use and reduce the time spent searching through a long document.

## 2. System Architecture

![system diagram](system.png)

## 3. Key Technical Decisions

### 3.1 LLM Selection

The project uses the flan-t5-base model from Google for two reasons.
First, this project was limited to have a solution which can be used on any standard laptop. That's why over the cost of getting accurate responses, this solution is rather planned to be lightweight. Second, the pipeline was created to be fully self-contained, so it avoids external service costs, and it makes the system easier to set up without any API keys.

### 3.2 Vector Database Choice

For building the vector database the project uses the Chroma library, as it provides a simple Python-native solution both for local vector storage, reasonable metadata and easy retrieval. 

### 3.3 Embedding model Selection

As this project's main goal is to be lightweight, Python-native, and self-contained, it uses the all-MiniLM-L6-v2 embedding model from the sentence-transformers library.

### 3.4 Chunking Strategy

The first attempt was to have all the text get chunked to approximately 500 tokens per chunk. However after several attempts, it did not work really well, as there are a lot of sections which are quite short and they give too much noise to each chunk. This is why the current solution uses the TOC as a reference and creates a chunk from each section. It uses two simple extra steps after that. First it creates smaller chunks from the sections that are above 500 tokens. Second it merges chunks that are too small, with their neighbors if they have any. This chunking strategy tries to balance between sections that are longer than 500 tokens and shorter than 60 tokens. This way the noise of the answers doesn't get carried away, but it has enough context to generate responses.

### 3.5 Framework Choice

This custom RAG pipeline doesn't use any orchestration framework, but lightweight python libraries. It aims to be really simple to run without any framework overhead.

## 4. How I Would Measure Success In Production

There are several measurements that can show the success of this pipeline in production. First, the relevance of each answer could be tracked, and validated by a testing team. Second, the memory and CPU usage could be monitored to have a better understanding of the efficiency of the pipeline. Third, the design and overall user experience could be tracked by surveying. Fourth, typos, slang, or rarely used words could be used to test the model's general understanding. Fifth, measuring the difference between the retrieved chunks and the generated answer, could show us the precision of the LLM model.

## 5. Demo Examples

### Example 1

- **Question:** What is the pay period?
- **Generated answer:** bi-weekly cycle.
- **Document:** Employees will be paid on a bi-weekly cycle unless pay day falls on a holiday or weekend, in which case staff will be paid on the last working day before that holiday or weekend. Employees are encouraged to have direct deposit payroll...
- **Result:** Correct.

### Example 2

- **Question:** What is the holiday policy?
- **Generated answer:** CDC recognizes the following paid holidays: 1. New Year's Day 6. Labor Day 7. Columbus Day 8. Veteran's Day 9. Thanksgiving 10. Christmas Day
- **Document:** Holidays CDC recognizes the following paid holidays: 1.New Year’s Day, 2.Martin Luther King Jr. Day, 3.President’s Day, 4.Memorial Day 5.Independence Day, 6.Labor Day, 7.Columbus Day, 8.Veteran’s Day, 9.Thanksgiving, 10.Christmas Day,
- **Result:** It covers almost every holiday.

### Example 3

- **Question:** What is the drug policy?
- **Generated answer:** CDC does and will continue to provide a drug-free work place.
- **Document:** CDC is a drug-free work place and following is the organization’s drug-free work place policy: CDC does and will continue to provide a drug-free work place by: ...
- **Result:** It covers the main part.

### Example 4

- **Question:** What is the travel policy?
- **Generated answer:** Employees will be reimbursed for approved business travel and other expenses that is preapproved by the employee's immediate supervisor.
- **Document:** Employees will be reimbursed for approved business travel and other expenses that is pre-approved by the employee’s immediate supervisor. Travel expenses and other expenses include the following: ...
- **Result:** The main part is covered, but some details are missing.


## 6. Test/Evaluation Suite

I evaluated the pipeline using demo policy questions. The questions covered topics like pay period, holidays, travel reimbursement, and drug policy.

Evaluation criteria:

- Relevance: whether the answer addressed the user’s question
- Faithfulness: whether the answer was supported by the retrieved document chunk
- Context precision: whether the retrieved section was actually correct

Observed results:

The system performed better on direct policy questions rather than on broader questions. Retrieval quality was acceptable, but answer generation quality was quite limited by the generation model. In some cases, the answers were correct but too short or incomplete.


## 7. Limitations

The project is quite limited because of the given resource restrictions. So it has some known limitations: small generation model quality, imperfect synonym handling, sensitivity to retrieval phrasing, occasional weak summarization quality, dependence on document structure (TOC).

## 8. What Did Not Work Well

There were some scenarios where fine-tuning the parameters caused some undesired results. The top-k setting in the early stages of the project caused a lot of extra noise in the answer generation. The prompt had many different versions, but in the end it didn't seem to impact the results really. At the first attempt the chunk logic didn't include the sections which led to a lot of extra noise in answer generation.

## 9. Next Steps

The pipeline could be greatly improved by choosing a more advanced LLM and embedding model. Moreover, developing a better splitting and chunking strategy, or experiment with higher temperature and sampling, could give better performance.

## 10. Reflection

All in all, with its known limitations this project was a success for me. I'm really interested in the process of creating smart solutions of everyday repetitive tasks, like checking the policy or any other long document to get the right information you need. I aimed to reduce the time needed for information search, so people can stay focused on more important tasks.
