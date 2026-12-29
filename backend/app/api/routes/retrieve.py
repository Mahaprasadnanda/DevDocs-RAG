from fastapi import APIRouter, HTTPException
from app.retrieval.models import RetrievalRequest, RetrievalResponse
from app.retrieval.service import retrieval_service, IndexUnavailableError

router = APIRouter()

@router.post("/", response_model=RetrievalResponse)
def retrieve_documents(request: RetrievalRequest):
    if not request.query or not request.query.strip():
        raise HTTPException(status_code=422, detail="Query cannot be empty or whitespace only.")
        
    try:
        kwargs = {}
        if request.min_score is not None:
            kwargs["min_score"] = request.min_score
        if request.technology is not None:
            kwargs["technology"] = request.technology
        if request.version is not None:
            kwargs["version"] = request.version
        if request.retrieval_mode != "semantic":
            kwargs["retrieval_mode"] = request.retrieval_mode
            kwargs["rrf_k"] = request.rrf_k
        if request.bm25_min_score is not None:
            kwargs["bm25_min_score"] = request.bm25_min_score

        if kwargs:
            results = retrieval_service.retrieve(request.query, top_k=request.top_k, **kwargs)
        else:
            results = retrieval_service.retrieve(request.query, request.top_k)

        detected_tech = request.technology
        if not detected_tech and results and results[0].technology:
            detected_tech = results[0].technology

        return RetrievalResponse(
            query=request.query,
            results=results,
            total_results=len(results),
            detected_technology=detected_tech,
            retrieval_mode=request.retrieval_mode,
        )
    except IndexUnavailableError as e:
        raise HTTPException(status_code=503, detail=str(e))
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail="An internal server error occurred.")
