// Siluetas de WPClipart, dominio público: commons.wikimedia.org/wiki/File:Sign_language_V.svg
// Cada recuadro de gestos.png conserva 43 × 43 puntos. El brillo determina su radio.
const control = document.querySelector('#gestos')
const letra = control.querySelector('span')
const ctx = control.querySelector('canvas').getContext('2d')
const letras = ' VLYWBC'
const reducir = matchMedia('(prefers-reduced-motion: reduce)')
const atlas = new Image()

// Al dividir por mitades alternando ejes, los puntos vecinos viajan juntos.
function ordenar(puntos, eje = 0) {
  if (puntos.length < 2) return puntos
  puntos.sort((a, b) => a[eje] - b[eje])
  const mitad = Math.floor(puntos.length / 2)
  return ordenar(puntos.slice(0, mitad), 1-eje).concat(ordenar(puntos.slice(mitad), 1-eje))
}

atlas.onload = () => {
  const lado = atlas.height
  const formas = [ordenar(Array.from({length:43*43}, (_, i) =>
    [38 + (i%43 - 21)*1.3, 38 + (Math.floor(i/43) - 21)*1.3, .39]))]
  ctx.drawImage(atlas, 0, 0)
  for (let x = 0; x < atlas.width; x += lado) {
    const pixeles = ctx.getImageData(x, 0, lado, lado).data
    const puntos = []
    for (let i = 0; i < lado*lado; i++) {
      const brillo = pixeles[4*i]
      if (brillo) puntos.push([i%lado + .5, Math.floor(i/lado) + .5, brillo/510])
    }
    formas.push(ordenar(puntos))
  }
  ctx.scale(ctx.canvas.width / lado, ctx.canvas.height / lado)
  const tinta = ctx.createLinearGradient(0, lado, lado, 0)
  tinta.addColorStop(.28, '#152638')
  tinta.addColorStop(.7, '#007f73')
  tinta.addColorStop(1, '#14b8a6')
  ctx.fillStyle = tinta

  function dibujar(indice, avance) {
    const origen = formas[indice], destino = formas[(indice+1) % formas.length]
    ctx.clearRect(0, 0, lado, lado)
    ctx.beginPath()
    for (let i = 0; i < origen.length; i++) {
      const [x, y, r] = origen[i], [u, v, s] = destino[i]
      // La onda cruza la matriz en diagonal. Al llegar, cada punto encaja en su celda.
      const t = Math.min(1, Math.max(0, avance*1.3 - .3*(x+y)/(2*lado)))
      const p = t*t*(3-2*t), curva = .85*p*(1-p)
      const cx = x + (u-x)*p - (v-y)*curva
      const cy = y + (v-y)*p + (u-x)*curva
      const radio = r + (s-r)*p
      ctx.moveTo(cx+radio, cy)
      ctx.arc(cx, cy, radio, 0, 2*Math.PI)
    }
    ctx.fill()
  }

  let indice = reducir.matches ? 1 : 0, pausado = reducir.matches
  let transcurrido = 0, anterior, fotograma
  function animar(ahora) {
    transcurrido += ahora - (anterior ?? ahora)
    anterior = ahora
    const espera = indice === 0 ? 500 : 2200
    if (transcurrido >= espera) {
      const avance = (transcurrido - espera) / 1200
      if (avance >= 1) {
        indice = (indice+1) % formas.length
        transcurrido = 0
        letra.textContent = letras[indice]
        dibujar(indice, 0)
      } else {
        dibujar(indice, avance)
      }
    }
    fotograma = requestAnimationFrame(animar)
  }

  function actualizar() {
    cancelAnimationFrame(fotograma)
    anterior = undefined
    control.setAttribute('aria-pressed', pausado)
    control.title = pausado ? 'Reanudar animación' : 'Pausar animación'
    if (!pausado && !control.hidden && !document.hidden) fotograma = requestAnimationFrame(animar)
  }
  control.onclick = () => { pausado = !pausado; actualizar() }
  reducir.onchange = () => { pausado = reducir.matches; actualizar() }
  document.addEventListener('visibilitychange', actualizar)
  new MutationObserver(actualizar).observe(control, {attributeFilter:['hidden']})
  letra.textContent = letras[indice]
  dibujar(indice, 0)
  actualizar()
}
atlas.src = '/static/gestos.png'
