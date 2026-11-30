"""``POST /feedback``: a thumbs up or down on an answer, with an optional comment."""

import uuid
from typing import Annotated, Literal

from fastapi import APIRouter, Depends, Response
from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy import select
from sqlalchemy.dialects.postgresql import insert

from lex.api.deps import api_error, get_services, rate_limited
from lex.api.services import Services
from lex.db.models import ChatMessage, Feedback

router = APIRouter(tags=["feedback"])


class FeedbackRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    message_id: uuid.UUID
    """The assistant message, as the ``meta`` event of its answer named it."""
    rating: Literal["up", "down"]
    comment: str | None = Field(default=None, max_length=1000)


@router.post("/feedback", status_code=204, dependencies=[Depends(rate_limited("feedback"))])
async def feedback(
    body: FeedbackRequest, services: Annotated[Services, Depends(get_services)]
) -> Response:
    """Rate an answer; rating it again replaces the earlier rating."""
    rating = 1 if body.rating == "up" else -1
    comment = body.comment.strip() if body.comment and body.comment.strip() else None
    async with services.engine.begin() as conn:
        role = await conn.scalar(select(ChatMessage.role).where(ChatMessage.id == body.message_id))
        if role != "assistant":
            raise api_error(404, "not_found", "No answer has this ID.")
        await conn.execute(
            insert(Feedback)
            .values(id=uuid.uuid4(), message_id=body.message_id, rating=rating, comment=comment)
            .on_conflict_do_update(
                index_elements=[Feedback.message_id], set_={"rating": rating, "comment": comment}
            )
        )
    return Response(status_code=204)
