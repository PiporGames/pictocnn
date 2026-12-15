const panel = document.querySelector('#prediccion')
const buscar = selector => panel.querySelector(selector)
const lienzo = buscar('#lienzo'), borrar = buscar('#borrar'), modo = buscar('#modo')
const zona = buscar('#zona'), archivo = buscar('input'), imagen = buscar('#zona img')
const aviso = buscar('#aviso-prediccion'), resultado = buscar('#resultado')
const inicial = aviso.textContent
const ctx = lienzo.getContext('2d')
let version = 0, trazos = [], puntero = null, ocupado = false, pendiente = false

// Al cambiar de entrada se descartan las predicciones pendientes de la anterior.
function limpiar(mensaje = inicial) {
  version++
  trazos = []
  puntero = null
  pendiente = false
  ctx.clearRect(0, 0, lienzo.width, lienzo.height)
  resultado.hidden = imagen.hidden = true
  buscar('#zona span').hidden = aviso.hidden = false
  URL.revokeObjectURL(imagen.src)
  imagen.removeAttribute('src')
  buscar('#entrada-cnn').removeAttribute('src')
  aviso.textContent = mensaje
}

async function analizar(blob, id) {
  const cuerpo = new FormData()
  cuerpo.append('imagen', blob, blob.name || 'dibujo.png')
  try {
    const r = await fetch('/predecir', {method:'POST', body:cuerpo})
    const datos = await r.json()
    if (id !== version) return
    if (!r.ok) {
      resultado.hidden = true
      aviso.hidden = false
      aviso.textContent = datos.error
      return
    }
    aviso.hidden = true
    resultado.hidden = false
    const clase = buscar('#clase')
    if (clase.value !== datos.clase) clase.value = datos.clase
    buscar('#entrada-cnn').src = datos.entrada
    panel.querySelectorAll('.candidato').forEach((fila, i) => {
      const {clase, confianza} = datos.opciones[i]
      fila.querySelector('b').textContent = clase
      fila.querySelector('progress').value = confianza
      fila.querySelector('span').textContent = confianza < .0001 ? '< 0,01 %' : porcentaje(confianza)
    })
  } catch {
    if (id !== version) return
    resultado.hidden = true
    aviso.hidden = false
    aviso.textContent = 'No se pudo analizar la imagen. Comprueba la conexión con la aplicación.'
  }
}

function pintar(c, ancho, color) {
  c.lineWidth = ancho
  c.strokeStyle = color
  c.lineCap = c.lineJoin = 'round'
  c.beginPath()
  for (const trazo of trazos) {
    c.moveTo(...trazo[0])
    for (const p of trazo) c.lineTo(...p)
  }
  c.stroke()
}

// Igual que Quick, Draw!: dibujo centrado en 256 unidades, trazo blanco de 16 y margen de 16.
const copia = document.createElement('canvas')
copia.width = copia.height = 304
const mini = copia.getContext('2d')
async function reconocer() {
  if (ocupado) return pendiente = true
  ocupado = true
  pendiente = false
  const id = version, puntos = trazos.flat()
  const [x1, x2, y1, y2] = [0, 1].flatMap(eje => {
    const valores = puntos.map(p => p[eje])
    return [Math.min(...valores), Math.max(...valores)]
  })
  const escala = 256 / Math.max(x2-x1, y2-y1, 1)
  mini.setTransform(1, 0, 0, 1, 0, 0)
  mini.fillRect(0, 0, 304, 304)
  mini.setTransform(escala, 0, 0, escala, 152 - escala*(x1+x2)/2, 152 - escala*(y1+y2)/2)
  pintar(mini, 16/escala, 'white')
  await analizar(await new Promise(listo => copia.toBlob(listo)), id)
  ocupado = false
  // Solo se analiza el estado más reciente, aunque la red tarde en responder.
  if (pendiente) reconocer()
}

function posicion(e) {
  const r = lienzo.getBoundingClientRect()
  return [(e.clientX-r.left) * lienzo.width/r.width, (e.clientY-r.top) * lienzo.height/r.height]
}
lienzo.onpointerdown = e => {
  if (puntero !== null || e.button) return
  puntero = e.pointerId
  lienzo.setPointerCapture(puntero)
  trazos.push([posicion(e)])
  pintar(ctx, 18, '#152638')
}
lienzo.onpointermove = e => {
  if (e.pointerId !== puntero) return
  trazos.at(-1).push(posicion(e))
  ctx.clearRect(0, 0, lienzo.width, lienzo.height)
  pintar(ctx, 18, '#152638')
  reconocer()
}
lienzo.onpointerup = lienzo.onpointercancel = e => {
  if (e.pointerId !== puntero) return
  puntero = null
  reconocer()
}
borrar.onclick = () => limpiar()

function elegir(subir) {
  lienzo.hidden = borrar.hidden = subir
  zona.hidden = !subir
  modo.textContent = subir ? 'Dibujar' : 'Subir imagen'
  limpiar(subir ? 'Elige una imagen con un dibujo de trazo oscuro sobre fondo claro.' : inicial)
}
modo.onclick = () => elegir(zona.hidden)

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
new MutationObserver(() => { if (panel.hidden) elegir(false) }).observe(panel, {attributeFilter:['hidden']})
