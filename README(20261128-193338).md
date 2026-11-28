# TerritorioPulse RAG — Pasto (2019–2025)

Aplicación **Streamlit** para consultar evidencia documental y registros sobre desempleo y dinámica de sociedades en San Juan de Pasto. Adaptada del notebook `TerritorioPulse_RAG_Pasto_Colab.ipynb`.

## Archivos

El repositorio necesita exactamente estos tres archivos en su raíz:

```
app.py
requirements.txt
README.md
```

## Ejecución local

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Despliegue en Streamlit Community Cloud

1. Crea un repositorio propio en GitHub y sube los tres archivos a la raíz.
2. En https://share.streamlit.io/ selecciona el repositorio y `main`.
3. Usa `app.py` como **Main file path**.
4. Despliega. La aplicación muestra de inmediato los registros integrados del notebook y consulta el anexo GEIH del DANE. Si el DANE no responde, conserva el respaldo documental disponible sin fabricar cifras.
5. Para el artículo final, utiliza **Incluir artículo y documentos** en la barra lateral. Los archivos cargados son temporales durante la sesión. No se conservan en servidor ni Drive.
6. Opcional: **Incorporar PDFs oficiales al corpus** indexa los textos descargados, si están disponibles.

## RAG extractivo y modo generativo

El modo predeterminado funciona **sin cuentas ni claves API**: fragmenta registros y documentos, indexa con TF-IDF de palabras y caracteres y devuelve pasajes con ubicación, título y referencia. Las similitudes indican coincidencia textual, no verdad causal.

Para generar redacción resumida a partir de evidencias, configura la clave en **Streamlit Cloud → App settings → Secrets**:

```toml
GEMINI_API_KEY = "tu_clave_privada"
```

No publiques credenciales en el repositorio. Al activar Gemini, los fragmentos se envían al proveedor del modelo. Es opcional; si falla, el programa conserva el modo extractivo.

## Fuentes y definiciones

- **DANE, GEIH**: [anexo de diciembre 2025](https://www.dane.gov.co/files/operaciones/GEIH/anex-GEIH-dic2025.xlsx), hoja `Total 23 ciudades A.M. Trim`. Se valida bloque de Pasto y fila de tasa de desocupación. Las cifras corresponden a **trimestres móviles**: periodos solapados no se interpretan como observaciones independientes.
- **DANE, históricos GEIH**: https://www.dane.gov.co/index.php/estadisticas-por-tema/mercado-laboral/empleo-y-desempleo/geih-historicos.
- **Cámara de Comercio de Pasto, Estudio Económico 2025**: https://ccpasto.org.co/2024/wp-content/uploads/2026/01/Documento-3-Estudio-Economico-CCPasto-2025.pdf. Serie del notebook de **sociedades** inscritas/renovadas/canceladas 2019–2025, no todas las empresas. Es necesario cotejar las tablas del documento si se utilizarán como evidencia científica definitiva.
- **Respaldo de tasas**: medias descriptivas extraídas del Colab original para 2019 y 2021–2025. **No son tasas anuales oficiales**. En 2020 no hay cuatro trimestres válidos en ese respaldo.
- **Artículo propio**: debe cargarse en PDF/DOCX para que forme parte del RAG. No se incluye el texto definitivo por no haber sido aportado a este paquete.

## Control de calidad y límites

- Ante descargas bloqueadas se señala la indisponibilidad en auditoría sin falsificar resultados.
- La descarga DANE se almacena en caché 8 horas y su contenido se identifica por SHA256.
- Indexa PDF con texto seleccionable; PDF escaneados requieren OCR previo.
- Los documentos subidos están limitados a 20 MB y 300 páginas de texto por PDF; las fuentes pueden cambiar de estructura.
- La recuperación no prueba que un enunciado sea correcto; contrasta las citas con sus documentos.
- **No se estima aquí un modelo causal ni un SpVAR:** esta es la herramienta RAG complementaria al Colab 1 y al observatorio.

## Recomendación para la entrega

Comparte tres enlaces independientes: **Colab econométrico**, **RAG Streamlit** y **Observatorio Streamlit**. Incluye el artículo en el RAG antes de mostrarlo al docente. Para disponibilidad permanente del artículo, publícalo en un repositorio con licencia y consentimiento pertinentes y adapta el código para ingestión automática; la carga temporal es apropiada para una demostración en sesión.
