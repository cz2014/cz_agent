if first time to prepare node (of cause we don't have tool calls):
    user's response = 'first_time'

#here
if has tool calls or first time to prepare node:
    if user's response is not empty:
        if user's response is not in ["continue", "first_time"]:
            add user's response to the local message
        call _invoke_tool_llm, let LLM create new tool proposal
        return "await_approval"
    else (user's response is empty):
        execute the tool calls for at most max_reties-1 times
        if any tools never succeed:
            return "await_approval"
        else (all tools succeed at last):
            set user's response = "continue"
            go to #here
else (no tool calls and not first time to prepare node):
    return "finalize"