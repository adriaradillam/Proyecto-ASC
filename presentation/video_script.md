# Guion de Vídeo Corto (≤ 1 Minuto) — Defensa Final ASC

**Asignatura:** Applications of Soft Computing (ASC) — Track A: EEG Seizure Prediction  
**Límite estricto de la rúbrica:** **1 minuto máximo (15 % de la nota)**  
**Duración estimada del guion principal:** ~55–58 segundos (~140 palabras a ritmo claro)

---

## Guion Principal Locutado (≤ 60 s)

### [0:00 – 0:10] Slide 1: Gancho y Problema
> *"Predecir crisis epilépticas en EEG exige eliminar toda fuga de datos; si no, las métricas colapsan en la clínica."*

### [0:10 – 0:23] Slide 2: Protocolo Sin Fugas
> *"Auditamos tres pacientes de CHB-MIT: dieciocho crisis y dieciocho horas interictales a más de cuatro horas de cada crisis, con dieciocho canales, validación LOSO en tres vías y escalado solo en entrenamiento."*

### [0:23 – 0:36] Slide 3: Modelos y Representaciones
> *"Comparamos regresión logística sobre potencias de banda frente a complejidad, Random Forest, SVM, un MLP en PyTorch y EEGNet crudo, con alarma simétrica de tres ventanas consecutivas."*

### [0:36 – 0:51] Slide 4: Resultados Honestos y Error Analysis
> *"Todos superan el azar de Poisson. El baseline logra 100 % de sensibilidad, 1,11 falsas alarmas por hora y AUC 0,74; SVM alcanza 0,76 sin mejora significativa por bloques (p = 0,27), y las falsas alarmas aparecen agrupadas."*

### [0:51 – 0:58] Slide 5: Conclusión
> *"Sin fugas, un modelo lineal simple iguala a redes profundas; reducir las ráfagas de falsas alarmas es el reto clave. Gracias."*

---

## Apéndice: Preparación para Defensa Oral (Fuera del Vídeo de 1 Min)

### 1. ¿Por qué tu AUC (~0,70–0,76) es mucho menor que otros trabajos que reportan 0,99?
> **Respuesta:** *"Porque eliminamos tres fuentes reales de fuga: (1) el Z-score por archivo EDF, que filtraba la varianza de la crisis futura hacia las ventanas preictales; (2) el split aleatorio entre entrenamiento y validación sobre ventanas con 50 % de solapamiento; y (3) el uso de archivos interictales a menos de 4 horas de una crisis. Al exigir ≥4 h de separación, 18 canales alineados y LOSO en tres vías (train/val/test por crisis), obtenemos resultados realistas comparables a la literatura rigurosa."*

### 2. ¿Se confirmó tu hipótesis de que la complejidad o el aprendizaje profundo superan al baseline?
> **Respuesta:** *"No a nivel de cohorte: en bootstrap pareado por bloques (episodios de crisis y bloques interictales de 10 min, p bilateral), ningún modelo superó significativamente al baseline de potencias por banda (p entre 0,27 y 0,51). Sin embargo, el efecto depende del paciente: los rasgos de complejidad subieron +5,7 puntos en `chb01` pero bajaron en `chb05` y `chb10`, y EEGNet logró la menor tasa de falsas alarmas (0,81/h)."*

### 3. ¿Cuál es la principal limitación clínica detectada?
> **Respuesta:** *"El agrupamiento temporal de falsas alarmas en `chb05` (CV 1,60, Fano 1,51) y `chb10` (CV 1,65, Fano 1,40), probablemente ligado a cambios lentos de vigilancia o sueño no anotados en CHB-MIT, además del tamaño reducido de la cohorte (3 pacientes, 18 crisis)."*
