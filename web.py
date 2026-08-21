import shutil
import threading
import time
import uuid
from pathlib import Path

from flask import Flask, jsonify, render_template, request, send_file

from archive_utils import create_result_zip, extract_audio_files
from main import SUPPORTED_AUDIO_EXTENSIONS, load_model, transcribe_directory


BASE_DIR = Path(__file__).resolve().parent
WORK_DIR = BASE_DIR / "web_tasks"
RESULT_TTL_SECONDS = 24 * 60 * 60
DOWNLOAD_TIMEOUT_SECONDS = 15 * 60


class TaskManager:
    def __init__(self, work_dir=WORK_DIR, result_ttl=RESULT_TTL_SECONDS):
        self.work_dir = Path(work_dir)
        self.result_ttl = result_ttl
        self.lock = threading.Lock()
        self.model = None
        self.task = self._idle_task()
        shutil.rmtree(self.work_dir, ignore_errors=True)
        self.work_dir.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def _idle_task():
        return {
            "status": "idle",
            "message": "请选择 ZIP 文件开始转换",
            "completed": 0,
            "total": 0,
            "current_file": None,
            "errors": [],
            "job_dir": None,
            "result_path": None,
            "started_at": None,
            "finished_at": None,
            "download_started_at": None,
        }

    def _public_task_locked(self):
        public_task = {
            key: value
            for key, value in self.task.items()
            if key
            not in {
                "job_dir",
                "result_path",
                "started_at",
                "finished_at",
                "download_started_at",
            }
        }
        started_at = self.task.get("started_at")
        finished_at = self.task.get("finished_at")
        public_task["elapsed_seconds"] = (
            max(0, int((finished_at or time.time()) - started_at))
            if started_at
            else 0
        )
        return public_task

    def _cleanup_locked(self):
        job_dir = self.task.get("job_dir")
        if job_dir:
            shutil.rmtree(job_dir, ignore_errors=True)
        self.task = self._idle_task()

    def _expire_locked(self):
        download_started_at = self.task.get("download_started_at")
        if (
            self.task["status"] == "downloading"
            and download_started_at
            and time.time() - download_started_at >= DOWNLOAD_TIMEOUT_SECONDS
        ):
            self.task.update(
                status="completed",
                message="下载未完成，可以重新下载",
                download_started_at=None,
            )

        finished_at = self.task.get("finished_at")
        if (
            self.task["status"] in {"completed", "failed"}
            and finished_at
            and time.time() - finished_at >= self.result_ttl
        ):
            self._cleanup_locked()

    def snapshot(self):
        with self.lock:
            self._expire_locked()
            return self._public_task_locked()

    def submit(self, uploaded_file):
        with self.lock:
            self._expire_locked()
            if self.task["status"] != "idle":
                raise RuntimeError("当前有任务未结束，请稍后再试")

            job_dir = self.work_dir / uuid.uuid4().hex
            job_dir.mkdir(parents=True)
            archive_path = job_dir / "upload.zip"
            self.task = {
                **self._idle_task(),
                "status": "uploading",
                "message": "正在保存上传文件",
                "job_dir": job_dir,
                "started_at": time.time(),
            }

        try:
            uploaded_file.save(archive_path)
        except Exception:
            with self.lock:
                self._cleanup_locked()
            raise

        worker = threading.Thread(
            target=self._run,
            args=(job_dir, archive_path),
            name="voice-txt-worker",
            daemon=True,
        )
        worker.start()

    def _update_progress(self, completed, total, current_file):
        with self.lock:
            self.task.update(
                completed=completed,
                total=total,
                current_file=current_file,
                message=f"正在转换 {current_file}",
            )

    def _run(self, job_dir, archive_path):
        try:
            audio_dir = job_dir / "audio"
            txt_dir = job_dir / "txt"
            with self.lock:
                self.task.update(status="processing", message="正在检查 ZIP 文件")
            audio_files = extract_audio_files(
                archive_path, audio_dir, SUPPORTED_AUDIO_EXTENSIONS
            )

            with self.lock:
                self.task.update(total=len(audio_files), message="正在加载语音模型")
            if self.model is None:
                self.model = load_model()

            txt_files, errors = transcribe_directory(
                audio_dir,
                txt_dir,
                self.model,
                progress_callback=self._update_progress,
            )
            if not txt_files:
                detail = errors[0] if errors else "没有生成任何 TXT 文件"
                raise RuntimeError(detail)

            result_path = job_dir / "voicetxt.zip"
            create_result_zip(txt_files, result_path)
            message = "转换完成，可以下载"
            if errors:
                message = f"转换完成，{len(errors)} 个文件失败"
            with self.lock:
                self.task.update(
                    status="completed",
                    message=message,
                    errors=errors,
                    result_path=result_path,
                    finished_at=time.time(),
                    current_file=None,
                )
        except Exception as error:
            with self.lock:
                self.task.update(
                    status="failed",
                    message=str(error),
                    errors=[str(error)],
                    finished_at=time.time(),
                    current_file=None,
                )

    def begin_download(self):
        with self.lock:
            self._expire_locked()
            if self.task["status"] != "completed":
                return None
            result_path = self.task["result_path"]
            self.task.update(
                status="downloading",
                message="正在向浏览器传输结果",
                download_started_at=time.time(),
            )
            return result_path

    def finish_download(self, succeeded):
        with self.lock:
            if self.task["status"] != "downloading":
                return False
            if succeeded:
                self._cleanup_locked()
            else:
                self.task.update(
                    status="completed",
                    message="下载失败，可以重新下载",
                    download_started_at=None,
                )
            return True

    def clear_failed(self):
        with self.lock:
            if self.task["status"] != "failed":
                return False
            self._cleanup_locked()
            return True


app = Flask(__name__)
manager = TaskManager()


@app.get("/")
def index():
    return render_template("index.html")


@app.get("/api/tasks/current")
def current_task():
    return jsonify(manager.snapshot())


@app.post("/api/tasks")
def create_task():
    uploaded_file = request.files.get("file")
    if uploaded_file is None or not uploaded_file.filename:
        return jsonify(error="请选择 ZIP 文件"), 400
    if Path(uploaded_file.filename).suffix.lower() != ".zip":
        return jsonify(error="只支持 ZIP 文件"), 400
    try:
        manager.submit(uploaded_file)
    except RuntimeError as error:
        return jsonify(error=str(error)), 409
    except Exception as error:
        return jsonify(error=f"保存上传文件失败: {error}"), 500
    return jsonify(manager.snapshot()), 202


@app.get("/api/tasks/current/download")
def download_result():
    result_path = manager.begin_download()
    if result_path is None:
        return jsonify(error="当前没有可下载的结果"), 404
    response = send_file(
        result_path,
        as_attachment=True,
        download_name="voicetxt.zip",
        mimetype="application/zip",
    )
    return response


@app.post("/api/tasks/current/download/complete")
def complete_download():
    payload = request.get_json(silent=True) or {}
    succeeded = payload.get("succeeded") is True
    if not manager.finish_download(succeeded):
        return jsonify(error="当前没有正在下载的任务"), 409
    return jsonify(manager.snapshot())


@app.delete("/api/tasks/current")
def clear_task():
    if not manager.clear_failed():
        return jsonify(error="只能清理失败的任务"), 409
    return jsonify(manager.snapshot())


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, threaded=True)
