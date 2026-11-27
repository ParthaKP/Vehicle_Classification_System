import { useEffect, useState } from "react"
import { useNavigate } from "react-router-dom"
import { api, errorMessage } from "../api/client"
import type { Prediction } from "../api/types"
import PredictionResultCard from "../components/PredictionResultCard"
import UploadDropzone from "../components/UploadDropzone"
import { Button, ErrorBanner, PageHeading } from "../components/UI"

export default function ClassifyPage() {
  const [files, setFiles] = useState<File[]>([])
  const [preview, setPreview] = useState("")
  const [result, setResult] = useState<Prediction | null>(null)
  const [error, setError] = useState("")
  const [processing, setProcessing] = useState(false)
  const navigate = useNavigate()

  useEffect(() => {
    if (!files[0]) { setPreview(""); return }
    const url = URL.createObjectURL(files[0])
    setPreview(url)
    return () => URL.revokeObjectURL(url)
  }, [files])

  const selectFiles = (next: File[]) => { setFiles(next.slice(0, 1)); setResult(null); setError("") }
  const classify = async () => {
    if (!files[0]) return
    setProcessing(true); setError(""); setResult(null)
    try { setResult(await api.predict(files[0])) }
    catch (cause) { setError(errorMessage(cause)) }
    finally { setProcessing(false) }
  }

  return <>
    <PageHeading title="Classify an image" description="Upload a vehicle image for a prediction from the selected trained CNN." />
    {error && <ErrorBanner message={error} />}
    <div className="classification-grid">
      <section className="panel upload-panel"><div className="panel-heading"><div><h2>Image input</h2><p>The model processes the original image through the shared inference pipeline.</p></div></div>
        <UploadDropzone files={files} onFiles={selectFiles} />
        {preview && <div className="preview-wrap"><img src={preview} alt="Selected vehicle preview" /><div><strong>{files[0]?.name}</strong><small>{((files[0]?.size || 0) / 1024).toFixed(0)} KB</small></div><button className="icon-button" onClick={() => selectFiles([])} aria-label="Remove selected image">×</button></div>}
        <Button onClick={() => void classify()} disabled={!files.length || processing} className="full-button">{processing ? <><span className="button-spinner" />Classifying…</> : "Run classification"}</Button>
        {processing && <p className="processing-note">Sending image to the API and waiting for model inference.</p>}
      </section>
      {result ? <PredictionResultCard prediction={result} previewUrl={preview} /> :
        <section className="panel result-placeholder"><div className="placeholder-orbit">✳</div><h2>Your result will appear here</h2><p>Upload an image to see the predicted category, model confidence and all class scores.</p>
          {files.length > 0 && !processing && <Button variant="quiet" onClick={() => void classify()}>Classify selected image</Button>}
          {processing && <span className="spinner large-spinner" />}
        </section>}
    </div>
    {result && <div className="after-result"><span>Prediction #{result.id} is saved in history.</span><Button variant="secondary" onClick={() => navigate("/history")}>View history</Button><Button variant="quiet" onClick={() => { selectFiles([]); setResult(null) }}>Classify another</Button></div>}
  </>
}
