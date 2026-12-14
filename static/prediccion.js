const panel = document.querySelector('#prediccion')
const buscar = selector => panel.querySelector(selector)
const zona = buscar('#zona'), archivo = buscar('input'), imagen = buscar('#zona img')
const camara = buscar('#camara'), video = buscar('video'), capturar = buscar('#capturar')
const aviso = buscar('#aviso-prediccion'), resultado = buscar('#resultado')
const inicial = aviso.textContent
let version = 0, temporizador

// Al cambiar de entrada se descartan permisos o predicciones pendientes de la anterior.
function limpiar(mensaje = inicial) {
  version++
  clearTimeout(temporizador)
  video.srcObject?.getTracks().forEach(pista => pista.stop())
  video.srcObject = null
  video.hidden = capturar.hidden = imagen.hidden = resultado.hidden = true
  zona.hidden = buscar('#zona span').hidden = aviso.hidden = false
  buscar('#camara span').textContent = 'Usar webcam'
  camara.setAttribute('aria-pressed', 'false')
  URL.revokeObjectURL(imagen.src)
  imagen.removeAttribute('src')
  buscar('#entrada-cnn').removeAttribute('src')
  aviso.textContent = mensaje
}

async function analizar(blob, id) {
  const cuerpo = new FormData()
  cuerpo.append('imagen', blob, blob.name || 'webcam.jpg')
  try {
    const r = await fetch('/predecir', {method:'POST', body:cuerpo})
    const datos = await r.json()
    if (id !== version) return
    if (!r.ok) return limpiar(datos.error)
    aviso.hidden = true
    resultado.hidden = false
    const letra = buscar('#letra')
    if (letra.value !== datos.letra) letra.value = datos.letra
    buscar('#entrada-cnn').src = datos.entrada
    panel.querySelectorAll('.candidato').forEach((fila, i) => {
      const {letra, confianza} = datos.opciones[i]
      fila.querySelector('b').textContent = letra
      fila.querySelector('progress').value = confianza
      fila.querySelector('span').textContent = confianza < .0001 ? '< 0,01 %' : porcentaje(confianza)
    })
  } catch {
    if (id === version) limpiar('No se pudo analizar la imagen. Comprueba la conexión con la aplicación.')
  }
}

function cargar(foto) {
  if (!foto) return
  limpiar('Analizando imagen…')
  if (!['image/png','image/jpeg'].includes(foto.type) || foto.size > 10000000) {
    aviso.textContent = 'Usa un PNG o JPEG de hasta 10 MB.'
    return
  }
  imagen.src = URL.createObjectURL(foto)
  imagen.hidden = false
  buscar('#zona span').hidden = true
  analizar(foto, version)
}

archivo.onchange = () => {
  cargar(archivo.files[0])
  archivo.value = ''
}
zona.ondragover = e => {
  e.preventDefault()
  zona.classList.add('arrastre')
}
zona.ondragleave = () => zona.classList.remove('arrastre')
zona.ondrop = e => {
  e.preventDefault()
  zona.classList.remove('arrastre')
  if (e.dataTransfer.files.length > 1) return limpiar('Arrastra una sola imagen cada vez.')
  cargar(e.dataTransfer.files[0])
}

// Recorte cuadrado y reflejado, igual que la vista de la webcam.
const lienzo = document.createElement('canvas')
lienzo.width = lienzo.height = 360
const ctx = lienzo.getContext('2d')
ctx.setTransform(-1, 0, 0, 1, 360, 0)
function fotograma(id, fijar = false) {
  if (id !== version) return
  const w = video.videoWidth, h = video.videoHeight, lado = Math.min(w, h)
  if (!lado) return limpiar('La webcam no está enviando vídeo.')
  ctx.drawImage(video, (w-lado)/2, (h-lado)/2, lado, lado, 0, 0, 360, 360)
  lienzo.toBlob(async foto => {
    if (id !== version) return
    if (!foto) return limpiar('No se pudo capturar la imagen.')
    if (fijar) return cargar(foto)
    await analizar(foto, id)
    // Esperar al resultado evita acumular fotogramas si la red tarda en responder.
    if (id === version) temporizador = setTimeout(() => fotograma(id), 350)
  }, 'image/jpeg', .94)
}

camara.onclick = async () => {
  if (!video.hidden) return limpiar()
  if (!navigator.mediaDevices?.getUserMedia) return limpiar('La webcam requiere localhost o HTTPS y un navegador compatible.')
  limpiar('Esperando permiso para usar la webcam…')
  const id = version
  zona.hidden = true
  video.hidden = false
  buscar('#camara span').textContent = 'Cerrar webcam'
  camara.setAttribute('aria-pressed', 'true')
  try {
    const flujo = await navigator.mediaDevices.getUserMedia({video:{facingMode:'user'}, audio:false})
    if (id !== version) return flujo.getTracks().forEach(pista => pista.stop())
    video.srcObject = flujo
    flujo.getVideoTracks()[0].onended = () => {
      if (id === version) limpiar('La webcam se ha desconectado.')
    }
    await video.play()
    if (id !== version) return
    capturar.hidden = false
    aviso.textContent = 'Analizando en directo…'
    fotograma(id)
  } catch (error) {
    if (id === version) limpiar(error.name === 'NotAllowedError'
      ? 'Permite el acceso a la cámara en tu navegador o sube una imagen.'
      : 'No se pudo abrir la webcam. Comprueba que esté conectada y libre.')
  }
}
capturar.onclick = () => fotograma(version, true)
new MutationObserver(() => { if (panel.hidden) limpiar() }).observe(panel, {attributeFilter:['hidden']})
document.addEventListener('visibilitychange', () => { if (document.hidden && !video.hidden) limpiar() })
window.addEventListener('pagehide', () => limpiar())
