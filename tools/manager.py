import json
import logging
from typing import Any, Dict

from tools.core import ToolGroup, tool
from tools.python_code import execute_python_code

logger = logging.getLogger(__name__)


class InformalMathToolGroup(ToolGroup):
    def __init__(self, tool_config, log_requests=False):
        self.log_requests = log_requests
        self.enable_python_code = tool_config.get("enable_python_code", True)
        self.python_code_timeout = tool_config.get("python_code_timeout", 30)
        super().__init__(name="InformalMathToolGroup")

    @tool
    def python_code(self, code: str) -> Dict[str, Any]:
        """
        Execute Python code locally using subprocess and return the result.
        
        Args:
            code: The Python code to execute.
        
        Returns:
            A dictionary containing:
            - text_result: JSON string with execution results
            - score: 1 if execution successful, 0 otherwise
        """
        if not self.enable_python_code:
            return {
                "text_result": json.dumps({
                    "result": "Python code execution is not enabled.",
                    "status": "disabled"
                }),
                "score": 0
            }
        
        if not code or not code.strip():
            return {
                "text_result": json.dumps({
                    "result": "No code provided.",
                    "status": "error"
                }),
                "score": 0
            }
        
        try:
            execution_result = execute_python_code(
                code=code,
                timeout=self.python_code_timeout,
                log_requests=self.log_requests
            )
            
            run_status = execution_result.get("run_status", "Unknown")
            stdout = execution_result.get("stdout", "")
            stderr = execution_result.get("stderr", "")
            returncode = execution_result.get("returncode", -1)
            
            if run_status == "Finished":
                result_text = json.dumps({
                    "result": stdout,
                    "stderr": stderr,
                    "status": "success",
                    "returncode": returncode
                })
                if self.log_requests:
                    logger.info("python_code: Execution successful")
                return {
                    "text_result": result_text,
                    "score": 1
                }
            else:
                error_msg = stderr if stderr else f"Code execution failed: {run_status}"
                result_text = json.dumps({
                    "result": error_msg,
                    "stderr": stderr,
                    "status": "failed",
                    "returncode": returncode,
                    "run_status": run_status
                })
                if self.log_requests:
                    logger.warning(f"python_code: Execution failed - {run_status}")
                return {
                    "text_result": result_text,
                    "score": 0
                }
                
        except Exception as e:
            error_msg = f"Exception during python_code execution: {e}"
            result_text = json.dumps({
                "result": error_msg,
                "status": "error"
            })
            logger.error(error_msg)
            return {
                "text_result": result_text,
                "score": 0
            }
