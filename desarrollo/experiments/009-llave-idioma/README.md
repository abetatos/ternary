# 009 · Llave por idioma: ¿hay interferencia entre lenguas, y la quita una llave?

**Estado:** diseño (2026-12-29). Línea aparte del objetivo actual (007), sigue al [008](../008-densidad-bucle/README.md).

## Pregunta

En un ternario que aprende dos lenguas (castellano con euskera o con catalán), ¿se estorban? Si se estorban,
¿una llave por idioma lo reduce con los mismos trits?

## Por qué, tras el 008

En el 008 una llave no podía ganar: hechos al azar, sin nada común que compartir, y el freno era el entrenamiento,
no el almacenamiento. Aquí la llave no añade capacidad: puede quitar **interferencia** entre lenguas que comparten
mucho. En modelos pequeños esa interferencia existe (maldición del multilingüismo: Conneau et al. 2020;
X-MOD, Pfeiffer et al. 2022; Chang et al. 2023). La ganancia posible es como mucho lo que esa interferencia cuesta.

"Interferencia" junta tres cosas, y la llave solo arregla una:

| Causa | Qué es | ¿Lo arregla la llave? |
|---|---|---|
| Capacidad | las otras lenguas ocupan trits | no (límite del 008) |
| Identificar la lengua | al empezar la fila el modelo no sabe en qué lengua está | sí, pero también darle el idioma sin llave (B+id) |
| Conflicto de gradientes | dos lenguas piden lo contrario al mismo peso | **sí** |

## Datos

Los de Parámetro golfo, en `data/parametro-golfo/`. Cada fila son 1001 tokens
de una sola lengua: una fila es un ejemplo, sin cortes ni mezcla.

- **Entrenamiento:** las primeras filas de cada lengua entre las 490.000 primeras: 98.000 de es y 49.000 de eu y ca.
- **Validación:** filas 490.000-499.999 (10M tokens, las cuatro lenguas), nunca vistas.
- **Bytes por token:** es 4,1, gl 4,2, ca 3,6, eu 3,6. Por eso la métrica va en BPB.
- Hay algo de castellano dentro de gl y ca (estimado a ojo, 1-3 % de las filas).

## Diseño

**Modelo:** B de la referencia (25M, ternario BitNet b1.58 con STE), contexto 1000 y lote 16
(16k tokens por paso, como la referencia con 32 × 512).

**Métrica:** BPB por lengua en validación.

### Fase 0: ¿hay interferencia? (~2 h 30)

| Brazo | Datos | Tokens | Pasos | Para qué |
|---|---|---|---|---|
| es | es | 49M | 3063 | es solo, mismos tokens de es que las mezclas |
| es2 | es | 98M | 6125 | es solo, mismo cómputo que las mezclas |
| eu | eu | 49M | 3063 | eu solo |
| ca | ca | 49M | 3063 | ca solo |
| es+eu | mitad y mitad | 98M | 6125 | lengua sin parentesco (se espera capacidad) |
| es+ca | mitad y mitad | 98M | 6125 | lengua cercana (se espera conflicto) |

2 semillas por brazo. Tres medidas, una por causa:

1. **Neto:** BPB de cada lengua en la mezcla frente a sola. Para es: peor que `es` significa que la otra lengua
   estorba; entre `es` y `es2`, que lo ganado puede venir solo de los pasos extra.
2. **Conflicto:** en cada registro, coseno entre los gradientes de las dos lenguas, por capa, junto al de cada
   lengua consigo misma (la referencia del ruido), y pesos opuestos frente a lo que daría el azar. El coseno de
   un registro suelto es muy ruidoso: se compara la media de los registros.
3. **Identificar la lengua:** BPB por posición en la fila (0-63, 64-255, 256-999).

**Se pasa a la fase 1 si** el coseno medio entre lenguas sale ≤ 0 en alguna capa, o si una lengua pierde en la
mezcla frente a sola más que el ruido entre semillas y no solo en las primeras posiciones.

### Fase 1: llaves (solo si la fase 0 da conflicto; ~1 h 10, 1 semilla, luego 3 de la que gane)

| Brazo | Llave | Coste |
|---|---|---|
| M (la mezcla con conflicto) | ninguna | — |
| M+id | vector de idioma aprendido, sumado a la entrada | 4 × 512 fp |
| S | signo por idioma antes de relu², de una semilla; es va sin signo | 0 |
| G | ganancias de RMSNorm por idioma, aprendidas | ~33k fp |
| P | parte de las neuronas de la FFN privada por idioma (X-MOD pequeño); mismos trits | 0 |

M+id es el control: con llave el modelo sabe el idioma gratis, y M+id le da lo mismo sin llave. Una llave
cuenta si gana a M+id **y** baja el conflicto medido en la fase 0. Las llaves aprendidas se cuentan en bytes.

**Código** (todo en este experimento): `task.py` que lee el parquet y pasa `(ids, lang)` al modelo (el bucle
solo llama a `model(inputs)`), el monitor de gradientes por lengua y cada llave como pieza.

## Predicciones y criterio

Anotado antes de lanzar nada.

- es+eu: coseno entre lenguas cerca de 0, y es pierde algo frente a `es2` (capacidad).
- es+ca: coseno positivo en general, con alguna capa claramente por debajo de la referencia (conflicto).
- La llave, si ayuda, ayudará más en es+ca que en es+eu.
- Fase 1: P es la candidata. S y G dan poco.
- Ganancia de una llave: mejora el BPB ponderado frente a M+id con 3 semillas y el intervalo al 95 % no incluye el 0.

## Cómo reproducirlo

```bash
uv run python experiments/009-llave-idioma/scripts/prepare_data.py
scripts/lanzar.sh 009-fase0 bash experiments/009-llave-idioma/scripts/cola_fase0.sh
tail -f runs/logs/009-fase0.log
```

## Resultados

Pendiente.

## Limitaciones

- Las llaves usan la etiqueta `lang` de la fila. Si al usar el modelo no se conoce la lengua, haría falta deducirla
  del texto y el resultado no se traslada tal cual.
- Una sola escala (25M, 100M tokens): la interferencia cambia con el tamaño.
