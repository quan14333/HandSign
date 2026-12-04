# HandSign ↔ SignMate review boundary (proposed contract)

HandSign's `/evaluate` accepts a target label and video, then returns an AI result. It does not authenticate users, retain uploaded videos, or decide instructor permissions. SignMate Java already authenticates users and persists `PracticeSession` (`user_id`, `session_key`, `sign`, `verified`, timestamps), but has no uploaded practice-video entity, instructor authorization model, or instructor feedback API. Its `/api/practice/analyze` currently returns `AI_NOT_CONFIGURED`. Existing `CallReview` is for calls, not learner sign submissions.

Until those product and privacy decisions are made, **do not persist review submissions or expose student videos through HandSign**. The minimum integration contract is:

1. Authenticated learner uploads to SignMate, which creates a submission ID and owns access-controlled video storage. SignMate forwards the video and requested label to HandSign `/evaluate` over an internal channel. Do not trust a client-provided AI result or user ID.
2. SignMate stores the returned AI result separately from any instructor decision. Map `evaluation_state=NEEDS_REVIEW` or learner appeal to `PENDING_REVIEW`; `RECORD_AGAIN` remains a request to recapture. If inference errors, store a processing error, not a fabricated score.
3. Instructor list/get/decision endpoints in SignMate verify an explicit instructor role and authorized scope. The learner can read only their own submission and feedback. Video download uses the same authorization checks and short-lived access. Each decision records reviewer ID, time, outcome (`CORRECT`, `INCORRECT`, `RECORD_AGAIN`), optional comment, and audit history. Never overwrite the AI score with a teacher's decision.
4. Submission response should include `submission_id`, `ai_result`, `review_status`, `teacher_decision`, `teacher_comment`, and `reviewed_at`. The last three are null until reviewed. A verified alternate sign requires an instructor decision; recognition confidence alone cannot approve one.

SignMate needs a reviewed role policy, retention and storage location for personal videos, and a migration for submissions/review history before implementing these endpoints. `PracticeSession` cannot substitute for a submission: it has no video reference, AI result, instructor decision, or review history. No database schema is assumed here.
