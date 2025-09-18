from django.shortcuts import render
from django.conf import settings
from openai import OpenAI
import numpy as np
import os
from movie.models import Movie  # Asegúrate de importar el modelo de Movie si aún no lo has hecho

# Método robusto para obtener la API Key de OpenAI
def load_openai_key() -> str:
    # 1) Primero intenta por variable de entorno
    env_key = os.environ.get('openai_apikey') or os.environ.get('OPENAI_API_KEY')
    if env_key:
        return env_key.strip().replace('"', '')

    # 2) Luego intenta cargar desde un archivo openAI.env ubicado en BASE_DIR
    base_dir = getattr(settings, 'BASE_DIR', os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    env_path = os.path.normpath(os.path.join(base_dir, 'openAI.env'))
    if os.path.exists(env_path):
        with open(env_path, 'r', encoding='utf-8') as file:
            for line in file:
                if line.strip().startswith('openai_apikey'):
                    return line.split('=', 1)[1].strip().replace('"', '')

    # 3) Finalmente intenta una ruta relativa antigua (compatibilidad)
    legacy_path = os.path.normpath(os.path.join(os.path.dirname(__file__), '..', '..', 'openAI.env'))
    if os.path.exists(legacy_path):
        with open(legacy_path, 'r', encoding='utf-8') as file:
            for line in file:
                if line.strip().startswith('openai_apikey'):
                    return line.split('=', 1)[1].strip().replace('"', '')

    # Si no se encuentra, devuelve cadena vacía para permitir cargar la app sin romper migraciones
    return ''

# Inicializa perezosamente el cliente sólo si hay clave disponible
_OPENAI_API_KEY = load_openai_key()
client = OpenAI(api_key=_OPENAI_API_KEY) if _OPENAI_API_KEY else None

# Función para calcular similitud de coseno
def cosine_similarity(a, b):
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))

def recommend_movie(request):
    # Definir las variables para la película recomendada y la similitud
    best_movie = None
    max_similarity = -1

    # Si el formulario fue enviado
    if request.method == 'POST':
        prompt = request.POST.get('prompt', '')

        # Generar embedding del prompt (si hay clave; de lo contrario no calcula)
        if client is not None:
            response = client.embeddings.create(
                input=[prompt],
                model="text-embedding-3-small"
            )
            prompt_emb = np.array(response.data[0].embedding, dtype=np.float32)
        else:
            # Si no hay API Key, no se pueden calcular embeddings; se mantiene None
            prompt_emb = None

        # Buscar la película más similar
        for movie in Movie.objects.all():
            # Si no hay embeddings del prompt, no calcular similitud
            if client is None:
                break

            movie_emb = np.frombuffer(movie.emb, dtype=np.float32)
            similarity = cosine_similarity(prompt_emb, movie_emb)

            if similarity > max_similarity:
                max_similarity = similarity
                best_movie = movie

    # Mostrar la película recomendada, si la hay
    context = {
        'movie': best_movie,
        'similarity': max_similarity
    }

    # Renderizar la página de recomendación (usando recommend.html)
    return render(request, 'recommendation/recommend.html', context)
