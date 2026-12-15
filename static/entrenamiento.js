const panel = document.querySelector('#avance')
const boton = panel.querySelector('#movimiento')
const ctx = panel.querySelector('canvas').getContext('2d')
const reducir = matchMedia('(prefers-reduced-motion: reduce)')
ctx.setTransform(2, 0, 0, 2, 560, 200)
const tinta = ctx.createLinearGradient(-190, 100, 190, -100)
tinta.addColorStop(0, '#152638')
tinta.addColorStop(.58, '#007f73')
tinta.addColorStop(1, '#14b8a6')
ctx.fillStyle = tinta

// Tres mosaicos de 15 × 15 puntos comparten las mismas posiciones entre escenas.
// Casa, pez y estrella, un dibujo por mosaico.
const dibujos = [
  '       #                             #       ',
  '      ###                            #       ',
  '     ## ##          #####           # #      ',
  '    ##   ##       ###   ###  #      # #      ',
  '   ##     ##     ##       ####     #   #     ',
  '  ##       ##   ##         ## ######   ######',
  ' ##         ##  #  #        #  #           # ',
  '#################           #   ##       ##  ',
  '  #         #   #           #     #     #    ',
  '  #   ###   #   ##         ##     #     #    ',
  '  #   # #   #    ##       ####   #   #   #   ',
  '  #   # #   #     ###   ###  #   #  # #  #   ',
  '  #   # #   #       #####       #  #   #  #  ',
  '  #   # #   #                   ###     ###  ',
  '  ###########                   #         #  ',
]
const vuelta = Math.PI * 2
function punto(etapa, x, y, t) {
  const grupo = Math.floor((x+7)/15), u = x - grupo*15
  switch (etapa) {
    case 'descarga': {
      // Capas de datos que caen y se apilan.
      const z = (grupo + 1.5 + t*.75) % 3
      return [(u-y)*13 + (z-1.5)*4, (u+y)*3 + (z-1.5)*34, 2.1*Math.min(1, z*2, (3-z)*2)]
    }
    case 'datos': {
      const dispersion = Math.max(0, Math.sin(t*2 - x*.15)) ** 2
      return [grupo*166 + u*10 + 30*dispersion*Math.sin(x*5+y),
              y*10 + 22*dispersion*Math.cos(y*7-x), 3.6 - dispersion*1.6]
    }
    case 'Adam': {
      // Dos cintas entrelazadas, una por cada momento de Adam.
      const giro = x*.23 - t*1.7, lado = y%2 ? 1 : -1
      return [x*11, lado*59*Math.sin(giro) + y*3.5, 2.8 + lado*Math.cos(giro)]
    }
    case 'RMSprop': {
      const onda = Math.cos(Math.hypot(x, y*1.25)*.66 - t*2.7)
      return [x*10 + y*4, y*9 + onda*22, 2.8 + onda]
    }
    case 'SGD': {
      // El núcleo salta de plataforma en plataforma con una pausa en cada apoyo.
      if (y < 5) return [grupo*168 + (u-y-1.5)*6.5, (u+y+1.5)*2.8 + 51, 2.4]
      const paso = t*1.25 % 4, p = Math.min(1, (paso%1)*1.3)
      const centro = 1 - Math.abs(2 - Math.floor(paso) - p)
      const radio = (y-4)*9, angulo = x*vuelta/45
      return [centro*168 + radio*Math.cos(angulo), 14 - 304*p*(1-p) + radio*Math.sin(angulo), 1.8]
    }
    case 'evaluacion': {
      const trazo = dibujos[y+7][x+22] === '#'
      const lupa = Math.exp(-(((x-20*Math.sin(t*1.5))/5)**2))
      return [grupo*166 + u*10, (y+.5)*(10 + 2*lupa), trazo ? 3.4 + 1.4*lupa : .9 + lupa]
    }
    case 'fin':
    case 'error': {
      if (Math.abs(y) === 7) {
        const angulo = (x + (y>0 ? .5 : 0))*vuelta/45
        return [78*Math.cos(angulo), 78*Math.sin(angulo), 2.3]
      }
      const marca = etapa === 'fin' ? y === 3-Math.abs(x+1) : Math.abs(x) === Math.abs(y)
      return [x*10, y*10, marca && Math.abs(x) <= 4 ? 6 : 0]
    }
  }
}

const puntos = []
let etapa, origen, tiempo, anterior, fotograma, pausa = reducir.matches
function dibujar(ahora) {
  tiempo += (ahora - (anterior ?? ahora))/1000
  anterior = ahora
  const p = Math.min(1, tiempo/.65), mezcla = p*p*(3-2*p)
  ctx.clearRect(-280, -100, 560, 200)
  ctx.beginPath()
  for (let i = 0; i < 45*15; i++) {
    const destino = punto(etapa, i%45-22, Math.floor(i/45)-7, tiempo)
    if (p < 1 && origen[i]) {
      for (let j = 0; j < 3; j++) destino[j] = origen[i][j]*(1-mezcla) + destino[j]*mezcla
    }
    puntos[i] = destino
    const [x, y, r] = destino
    ctx.moveTo(x+r, y)
    ctx.arc(x, y, r, 0, vuelta)
  }
  ctx.fill()
  if (!pausa && (!boton.hidden || p < 1)) fotograma = requestAnimationFrame(dibujar)
}

function actualizar() {
  cancelAnimationFrame(fotograma)
  anterior = undefined
  if (panel.hidden || document.hidden || !panel.dataset.etapa) return
  if (etapa !== panel.dataset.etapa) {
    origen = puntos.slice()
    etapa = panel.dataset.etapa
    tiempo = 0
  }
  if (pausa) origen = []
  boton.hidden = etapa === 'fin' || etapa === 'error'
  boton.toggleAttribute('data-pausa', pausa)
  boton.ariaLabel = boton.title = pausa ? 'Reanudar animación' : 'Pausar animación'
  dibujar(performance.now())
}
boton.onclick = () => { pausa = !pausa; actualizar() }
reducir.onchange = () => { pausa = reducir.matches; actualizar() }
document.addEventListener('visibilitychange', actualizar)
new MutationObserver(actualizar).observe(panel, {attributeFilter:['hidden', 'data-etapa']})
actualizar()
