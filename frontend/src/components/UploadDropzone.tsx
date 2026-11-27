import { useRef, useState } from "react"

export default function UploadDropzone({ multiple = false, files, onFiles }: {
  multiple?: boolean; files: File[]; onFiles: (files: File[]) => void
}) {
  const inputRef = useRef<HTMLInputElement>(null)
  const [dragging, setDragging] = useState(false)
  const addFiles = (list: FileList | null) => {
    if (list) onFiles(Array.from(list))
  }
  return <div className={`dropzone ${dragging ? "dropzone-active" : ""}`}
    onDragOver={(event) => { event.preventDefault(); setDragging(true) }}
    onDragLeave={() => setDragging(false)}
    onDrop={(event) => { event.preventDefault(); setDragging(false); addFiles(event.dataTransfer.files) }}>
    <input ref={inputRef} type="file" accept="image/jpeg,image/png,image/webp,image/bmp,.jpg,.jpeg,.png,.webp,.bmp"
      multiple={multiple} className="sr-only" onChange={(event) => addFiles(event.target.files)} />
    <span className="upload-icon">↑</span>
    <strong>{dragging ? "Drop your images here" : multiple ? "Drop images to classify in a batch" : "Drop an image to get started"}</strong>
    <p>JPEG, PNG, WebP or BMP</p>
    <button className="button button-secondary" type="button" onClick={() => inputRef.current?.click()}>
      Browse {multiple ? "images" : "image"}
    </button>
    {files.length > 0 && <div className="selected-files">{files.map((file) => <span key={file.name + file.size}>{file.name}</span>)}</div>}
  </div>
}
